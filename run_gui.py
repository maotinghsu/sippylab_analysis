# -*- coding: utf-8 -*-
"""
run_gui.py  -  Tabbed GUI launcher for the sippylab cell scripts.

Runs the two Spyder-style ``#%%`` cell scripts in this package,
``run_intermediate_structure.py`` and ``run_analysis.py``, one cell per tab.

Design (see the project plan / CLAUDE.md):
  * Each ``#%%`` block becomes a tab. Cell source is kept BYTE-FOR-BYTE, so what
    runs here equals what runs in Spyder.
  * All cells of a script share ONE persistent namespace dict, so module-level
    globals set by an earlier cell (e.g. ``final_master_dataset`` ->
    ``dataset_cells`` -> ``cell_types_final``) are visible to later cells.
  * The interactive prompts embedded in the verbatim cells (``input(...)`` and
    ``QFileDialog.*``) are fed from the GUI by INJECTING shims into the shared
    namespace before exec — no cell text is edited. If a prompt was not
    pre-answered on the tab's form, the shim falls back to a live dialog (needed
    for the in-loop, preview-driven prompts in the ingestion script).

Nothing in ``sippylab_analysis`` or the two runner scripts is modified: the
existing analysis functions "remain" exactly as they are.

Launch:  python run_gui.py
Requires the ``ephys_behavior_analysis`` env (PyQt5 + the package deps).
"""
import io
import os
import re
import sys
import traceback
import contextlib

import numpy as np

# Force the NON-interactive Agg backend: matplotlib must NOT open its own figure
# windows. Previews are rendered into Qt windows by MatplotlibPreviewPatch, and
# saving goes through save_figure_multi. With an interactive backend (Qt5Agg) +
# plt.ion(), matplotlib pops a native window for every figure the moment it is
# created (independent of plt.show()), which duplicated the Qt previews.
import matplotlib
try:
    matplotlib.use("Agg")
except Exception:                      # pragma: no cover - fall back silently
    pass
import matplotlib.pyplot as plt
plt.ioff()                             # no auto-show on figure creation

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QCheckBox, QPushButton, QPlainTextEdit,
    QComboBox, QFileDialog, QInputDialog, QMessageBox, QGroupBox, QScrollArea,
    QSizePolicy, QDialog, QDialogButtonBox, QDockWidget,
)
from PyQt5.QtCore import Qt, QByteArray, QTimer, QEventLoop
from PyQt5.QtGui import QFont

try:                                   # embedded preview plots (optional)
    import pyqtgraph as pg
except Exception:                      # pragma: no cover
    pg = None

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- per-step dock layout persistence (JSON next to run_gui.py) -------------
# Each step tab hosts its boxes as draggable QDockWidgets; the arrangement is
# saved per step (key = "<script>::<step>") so it's restored next launch.
_LAYOUT_PATH = os.path.join(HERE, "run_gui_layout.json")


def load_layouts():
    """Load the saved dock layouts ``{step_key: base64_state}`` (tolerant)."""
    import json
    try:
        with open(_LAYOUT_PATH, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def save_layouts(mapping):
    """Persist the dock-layout mapping to the JSON file (best-effort)."""
    import json
    try:
        with open(_LAYOUT_PATH, "w", encoding="utf-8") as fh:
            json.dump(mapping, fh, indent=2)
    except Exception:
        pass


# In-memory dock-layout map (loaded from JSON at import, saved on GUI close).
# key = "<script>::step<N>" -> base64 QMainWindow.saveState() string.
ScriptPanel_LAYOUTS = load_layouts()


# The two scripts this GUI drives, in the order they are meant to be run.
# Fields: (label, path, autorun_cell0, preload_setup).
#   autorun_cell0 — run cell 0 at load and hide its tab (intermediate: just
#     imports/argparse, safe). Analysis cell 0 has file pickers, so it keeps its
#     tab (False).
#   preload_setup — at load, preload the PACKAGES + PARAMETER defaults (imports
#     + the USER SETTINGS constant assignments) WITHOUT running the file pickers
#     or save prompts. Used for Analysis so later cells see np/pd/params without
#     popping dialogs; the h5 load still happens when the user runs Step 1.
SCRIPTS = [
    ("Intermediate structure (ingestion)",
     os.path.join(HERE, "run_intermediate_structure.py"), True, False),
    ("Analysis",
     os.path.join(HERE, "run_analysis.py"), False, True),
]

# Marker for a risky exploratory tail (cells at/after it flagged in the UI). The
# old broken tail was removed from run_analysis.py, so nothing is risky now; set
# to a sentinel that won't be found so no cell is flagged.
STANDALONE_MARKER = "\x00__NO_RISKY_TAIL__\x00"

# Cells to merge into a single tab, keyed by script basename. Each group is a
# list of (cell_index, run_label). The cells appear as stacked sections in one
# tab, each with its own Run button. For the intermediate structure:
#   - Pre-check (cell 2) + Read-Characterization (cell 3): button "Read metafile"
#     / "Run cell".
#   - Read-Sound (cell 5) + Remove-unsaved-cells (cell 6): the sweep reader keeps
#     "Run cell"; the cleanup step keeps "Run cell".
MERGE_CELLS = {
    "run_intermediate_structure.py": [
        [(2, "▶ Read metafile"), (3, "▶ Run cell")],
        [(5, "▶ Run cell"), (6, "▶ Run cell")],
    ],
    # Analysis: Steps 1-3 merged into one tab —
    #   imports/h5 (cell 0) + settings (cell 1) + SECTION 1 build (cell 2), each
    #   with its own Run button. SECTION 3.1 (cell 6) + SECTION 3.2 (cell 7) stay
    #   merged (GoNoGo Steps 7+8). The passive group + movement cells are merged
    #   the same way (WN 13+15, Chords 14+16) so each passive mode has ONE
    #   "group + movement" tab like GoNoGo's 3.1+3.2, plus a separate
    #   representative tab (17 / 18). GoNoGo's intrinsic + Optopatch
    #   representative cells (11+12) share one tab with separate Run buttons.
    "run_analysis.py": [
        [(0, "▶ Run cell"), (1, "▶ Run cell"), (2, "▶ Run cell")],
        [(6, "▶ Run cell"), (7, "▶ Run cell")],
        [(11, "▶ Run intrinsic"), (12, "▶ Run optogenetics")],
        [(13, "▶ Run group"), (15, "▶ Run movement")],   # Whitenoise
        [(14, "▶ Run group"), (16, "▶ Run movement")],   # Chords
    ],
}

# --- Analysis-type modes (run_analysis.py only) ------------------------------
# The Analysis tab starts showing ONLY the merged "Steps 1-3" tab (imports/h5 +
# settings + SECTION 1) until the user chooses an analysis type. Each mode then
# reveals its own step tabs and sets ANALYSIS_TYPE in the shared namespace so the
# matching #%% cells run their body (the passive cells are guarded on it).
#
# Cell indices in run_analysis.py:
#   0 imports/h5   1 settings   2 SECTION 1 (build; passive-aware) -> MERGED as
#     "Steps 1-3", shown in EVERY mode.
#   3 SEC2  4 SEC2.1  5 SEC2.2  6 SEC3.1  7 SEC3.2   (GoNoGo)
#   8 SEC3(behav) 9 SEC4(intrinsic) 10 intrinsic-N/E
#   11 SEC4.5(rep intrinsic) 12 SEC4.6(rep Optopatch)
#   13 WN group  14 Chords group  15 WN movement  16 Chords movement
#   17 WN representative  18 Chords representative
# `cells` = the full ordered cell list a mode shows (cells 0,1,2 are merged by
# MERGE_CELLS into one tab). MERGE groups apply only when all their cells are in
# the mode's list.
_STEPS_123 = [0, 1, 2]
ANALYSIS_MODES = {
    "gonogo": {
        "label": "GoNoGo (behavioral)",
        "cells": _STEPS_123 + [3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    },
    "whitenoise": {
        "label": "Whitenoise (passive)",
        "cells": _STEPS_123 + [13, 15, 17],
    },
    "chords": {
        "label": "Chords (passive)",
        "cells": _STEPS_123 + [14, 16, 18],
    },
}
ANALYSIS_MODE_ORDER = ["gonogo", "whitenoise", "chords"]
# Initial view before any mode is picked: just the merged Steps 1-3 tab.
ANALYSIS_INITIAL_CELLS = list(_STEPS_123)


# =====================================================================
# 1. Cell parser  (verbatim split on #%%)
# =====================================================================
class Cell:
    """One ``#%%`` block of a script. ``source`` is kept byte-for-byte."""

    __slots__ = ("index", "title", "source", "lineno", "risky")

    def __init__(self, index, title, source, lineno, risky=False):
        self.index = index
        self.title = title
        self.source = source
        self.lineno = lineno
        self.risky = risky

    # --- what interactive sites does this cell contain? (drives the form) ---
    def dialog_kinds(self):
        """Return the set of QFileDialog kinds this cell calls, if any."""
        kinds = []
        if "getOpenFileNames" in self.source or "getOpenFileName" in self.source:
            kinds.append("open")
        if "getExistingDirectory" in self.source:
            kinds.append("dir")
        if "getSaveFileName" in self.source:
            kinds.append("save")
        return kinds

    def has_input(self):
        return bool(re.search(r"(?<![\w.])input\s*\(", self.source))


_CELL_RE = re.compile(r"^#%%(.*)$")


def _clean_comment(s):
    """Strip a comment line down to its text, or '' if it's a bare divider."""
    txt = s.strip().lstrip("#").strip()
    # A bare divider is only '=' / '-' characters (any length).
    if txt and set(txt) <= set("=-— "):
        return ""
    return txt


def _first_comment_text(lines):
    """First meaningful comment text among ``lines`` (skips dividers), stopping
    at the first non-comment code line. Prefers a SECTION-style header."""
    best = ""
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            txt = _clean_comment(ln)
            if not txt:
                continue                        # divider — keep scanning
            if "SECTION" in txt.upper():        # strongest signal — take it
                return txt
            if not best:
                best = txt                      # remember first real comment
            continue
        break                                   # hit code — stop
    return best


def _derive_title(marker_tail, following_lines, prev_trailing):
    """Best human title for a ``#%%`` cell.

    Priority: (1) inline text after ``#%%``; (2) a header among the cell's own
    leading comments; (3) a header in the PREVIOUS cell's trailing comment banner
    (run_analysis.py places its ``# SECTION ...`` banner just ABOVE the ``#%%``).
    Dividers (``# ====``) are skipped. Returns '' if nothing meaningful found.
    """
    tail = _clean_comment("#" + marker_tail)
    if tail:
        return tail
    own = _first_comment_text(following_lines)
    if own and "SECTION" in own.upper():
        return own
    prev = _first_comment_text(list(reversed(prev_trailing)))
    if prev and "SECTION" in prev.upper():
        return prev
    # No SECTION banner anywhere — fall back to the cell's own first comment,
    # then the previous banner text, then nothing.
    return own or prev


def parse_cells(path):
    """Split a script into ordered :class:`Cell` objects on ``^#%%`` lines.

    Cell 0 is everything before the first ``#%%`` (imports + settings). The
    concatenation of every cell's ``source`` reproduces the original file text
    exactly (verified in the tests), so execution matches Spyder.
    """
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    lines = text.splitlines(keepends=True)

    # Find the marker line indices.
    marker_idx = [i for i, ln in enumerate(lines) if _CELL_RE.match(ln)]
    # Boundaries: cell 0 = [0, first marker); then [marker_i, next marker).
    bounds = []
    if not marker_idx or marker_idx[0] != 0:
        bounds.append((0, marker_idx[0] if marker_idx else len(lines)))
    for k, mi in enumerate(marker_idx):
        end = marker_idx[k + 1] if k + 1 < len(marker_idx) else len(lines)
        bounds.append((mi, end))

    # Where does the risky standalone tail begin?
    risky_from = None
    for i, ln in enumerate(lines):
        if STANDALONE_MARKER in ln:
            risky_from = i
            break

    cells = []
    for idx, (start, end) in enumerate(bounds):
        block = lines[start:end]
        source = "".join(block)
        first = block[0] if block else ""
        m = _CELL_RE.match(first)
        if m:
            # Trailing comment banner of the previous block sits just above the
            # #%% line — look back far enough to span the long SECTION banners
            # (some are ~18 lines of prose before/after the header).
            prev_trailing = lines[max(0, start - 24):start]
            title = _derive_title(m.group(1), block[1:], prev_trailing)
        else:
            title = "Imports & settings"        # the pre-#%% preamble (cell 0)
        if not title:
            title = f"Cell {idx}"
        risky = risky_from is not None and start >= risky_from
        cells.append(Cell(idx, title, source, start + 1, risky))
    return cells


# =====================================================================
# 2. Shared namespace + input-injection shims
# =====================================================================
class GuiInput:
    """Callable that replaces ``input`` inside a running cell.

    Resolution order for each prompt:
      1. ``dynamic`` — a prompt-substring -> zero-arg callable, evaluated at call
         time (used for per-cell answers produced during the run, e.g. the R
         current step collected in the intrinsic preview dialog);
      2. ``answers`` — a prompt-substring -> canned string (from the tab form);
      3. a live Qt text prompt (in-loop / preview-driven prompts still work).
    Every prompt+answer is logged.
    """

    def __init__(self, log_fn):
        self.answers = {}          # normalized-substring -> str
        self.dynamic = {}          # normalized-substring -> callable()->str
        self._log = log_fn

    def set_answers(self, mapping):
        self.answers = {self._norm(k): v for k, v in (mapping or {}).items()}

    def set_dynamic(self, substr, fn):
        """Register a callable that produces the answer for prompts containing
        ``substr`` (evaluated fresh on each matching call)."""
        self.dynamic[self._norm(substr)] = fn

    def clear_dynamic(self):
        self.dynamic = {}

    @staticmethod
    def _norm(s):
        return re.sub(r"\s+", " ", str(s)).strip().lower()

    def __call__(self, prompt=""):
        key = self._norm(prompt)
        # 1. Dynamic answerers (per-cell values produced during the run).
        for pat, fn in self.dynamic.items():
            if pat and pat in key:
                val = str(fn())
                self._log(f"[input] {prompt!r} -> {val!r} (auto)")
                return val
        # 2. Exact-substring match against the pre-answers (form fields).
        for pat, val in self.answers.items():
            if pat and (pat in key or key in pat):
                self._log(f"[input] {prompt!r} -> {val!r} (form)")
                return val
        # 3. Fall back to a live dialog.
        text, ok = QInputDialog.getText(None, "Input requested", str(prompt))
        val = text if ok else ""
        self._log(f"[input] {prompt!r} -> {val!r} (dialog)")
        return val


class FileDialogPatch:
    """Temporarily patch the REAL ``PyQt5.QtWidgets.QFileDialog`` static methods.

    A cell may do its own ``from PyQt5.QtWidgets import QFileDialog`` at runtime,
    which rebinds the name and defeats any namespace-level shim. Patching the
    class methods on the actual module reaches every import path. When a preset
    path was supplied by the tab it is returned WITHOUT opening a dialog;
    otherwise the original method runs (native picker), so behavior is unchanged
    for un-preset cells. Use as a context manager around ``exec``.
    """

    _METHODS = ("getOpenFileNames", "getOpenFileName",
                "getExistingDirectory", "getSaveFileName")

    def __init__(self, preset, log_fn):
        self.preset = preset or {}
        self._log = log_fn
        self._orig = {}

    def __enter__(self):
        for name in self._METHODS:
            self._orig[name] = getattr(QFileDialog, name)
        preset, log, orig = self.preset, self._log, self._orig

        def _open_names(*a, **k):
            p = preset.get("open")
            if p:
                files = list(p) if isinstance(p, (list, tuple)) else [p]
                log(f"[QFileDialog.getOpenFileNames] -> {files} (form)")
                return files, ""
            return orig["getOpenFileNames"](*a, **k)

        def _open_name(*a, **k):
            p = preset.get("open")
            if p:
                f = p[0] if isinstance(p, (list, tuple)) else p
                log(f"[QFileDialog.getOpenFileName] -> {f} (form)")
                return f, ""
            return orig["getOpenFileName"](*a, **k)

        def _dir(*a, **k):
            p = preset.get("dir")
            if p:
                d = p[0] if isinstance(p, (list, tuple)) else p
                log(f"[QFileDialog.getExistingDirectory] -> {d} (form)")
                return d
            return orig["getExistingDirectory"](*a, **k)

        def _save(*a, **k):
            p = preset.get("save")
            if p:
                f = p[0] if isinstance(p, (list, tuple)) else p
                log(f"[QFileDialog.getSaveFileName] -> {f} (form)")
                return f, ""
            return orig["getSaveFileName"](*a, **k)

        QFileDialog.getOpenFileNames = staticmethod(_open_names)
        QFileDialog.getOpenFileName = staticmethod(_open_name)
        QFileDialog.getExistingDirectory = staticmethod(_dir)
        QFileDialog.getSaveFileName = staticmethod(_save)
        return self

    def __exit__(self, *exc):
        for name, fn in self._orig.items():
            setattr(QFileDialog, name, staticmethod(fn))
        return False


class QuitGuard:
    """Neutralize ``QApplication.quit``/``exit`` while a cell runs.

    Some verbatim cells call ``app.quit()`` to tear down the standalone script's
    Qt loop before saving (e.g. the intermediate-structure Step 7 save cell,
    ``app.quit()`` right after the save-dir dialog). Under the GUI, ``app`` is a
    QApplication sharing the SAME underlying Qt application as the GUI, so
    ``quit()`` closes the whole window. Patch ``quit``/``exit`` on the
    QApplication + QCoreApplication classes to no-ops for the duration of the
    exec, then restore. The cell's save logic still runs; only the shutdown is
    swallowed. Log a note so the swallow is visible.
    """

    def __init__(self, log_fn):
        self._log = log_fn
        self._orig = []

    def __enter__(self):
        from PyQt5.QtWidgets import QApplication as _QA
        from PyQt5.QtCore import QCoreApplication as _QCA
        log = self._log

        def _noop_quit(*_a, **_k):
            log("[QuitGuard] app.quit()/exit() suppressed (GUI stays open)")

        for cls in (_QA, _QCA):
            for name in ("quit", "exit"):
                if hasattr(cls, name):
                    self._orig.append((cls, name, getattr(cls, name)))
                    setattr(cls, name, _noop_quit)
        return self

    def __exit__(self, *exc):
        for cls, name, fn in self._orig:
            setattr(cls, name, fn)
        return False


class PyqtgraphExecPatch:
    """Make the pyqtgraph QC previews show + block under the GUI's event loop.

    The QC previews (``qc_preview_spontaneous_licks`` for Section 2.2 / Step 6,
    ``qc_preview_dlc_sweep`` for Section 3.1 / Step 7) create a pyqtgraph window
    with ``show=True`` and then call ``pg.exec()`` — a BLOCKING nested Qt loop.
    Inside the GUI's already-running loop that nested loop deadlocks / never
    renders, so the QC window doesn't appear after you click "Yes".

    This patches ``pyqtgraph.exec`` (the real module function the package calls)
    for the duration of a cell run so that, instead of starting a nested app
    loop, it runs a LOCAL ``QEventLoop`` that pumps the existing loop and blocks
    (responsively) until the just-opened pyqtgraph windows are closed — i.e.
    exactly the "show and wait until closed" behavior the package intends, but
    without the deadlock. Restored after the cell.
    """

    def __init__(self, log_fn):
        self._log = log_fn
        self._pg = None
        self._orig = {}

    def __enter__(self):
        try:
            import pyqtgraph as _pg
        except Exception:
            return self                      # pyqtgraph missing → nothing to do
        self._pg = _pg
        from PyQt5.QtWidgets import QApplication as _QA
        from PyQt5.QtCore import QEventLoop, QTimer
        log = self._log
        # pyqtgraph's own GraphicsView class (NOT QtWidgets.QGraphicsView — the
        # binding differs, so isinstance against the Qt class fails).
        try:
            _PGView = _pg.GraphicsView
        except Exception:
            _PGView = None

        def _visible_pg_views():
            app = _QA.instance()
            if app is None:
                return []
            out = []
            for w in app.allWidgets():       # allWidgets, not just top-level
                try:
                    if _PGView is not None and isinstance(w, _PGView) \
                            and w.isVisible() and w.window().isVisible():
                        out.append(w)
                except Exception:
                    continue
            return out

        def _exec(*_a, **_k):
            app = _QA.instance()
            if app is None:
                return 0
            loop = QEventLoop()
            timer = QTimer()
            timer.setInterval(120)
            # Give the just-created window a moment to appear before deciding
            # there's nothing to wait on (avoids returning instantly on a race,
            # and avoids hanging forever if no pg window ever shows).
            state = {"seen": False, "grace": 0}

            def _tick():
                views = _visible_pg_views()
                if views:
                    state["seen"] = True
                    return
                # No visible pyqtgraph view right now.
                if state["seen"]:
                    timer.stop(); loop.quit()          # it was open, now closed
                else:
                    state["grace"] += 1
                    if state["grace"] >= 8:            # ~1s with no window → bail
                        timer.stop(); loop.quit()

            timer.timeout.connect(_tick)
            timer.start()
            log("[qc] preview open — close the window to continue")
            loop.exec_()                     # responsive block until closed
            return 0

        for name in ("exec", "exec_"):
            if hasattr(_pg, name):
                self._orig[name] = getattr(_pg, name)
                setattr(_pg, name, _exec)
        return self

    def __exit__(self, *exc):
        if self._pg is not None:
            for name, fn in self._orig.items():
                setattr(self._pg, name, fn)
        return False


# Tracks the currently-open modal preview dialog (for close_all / cleanup).
_QT_FIGURE_WINDOWS = []


class QtFigureDialog(QDialog):
    """Sequential Qt window embedding a LIVE, interactive matplotlib figure.

    The actual matplotlib ``Figure`` is embedded via ``FigureCanvasQTAgg`` with a
    ``NavigationToolbar2QT``, so the preview is fully interactive — pan, zoom-to-
    rectangle, home/back/forward, and the toolbar's own save button — inside the
    Qt dialog (no separate matplotlib backend window). A dedicated Qt event
    loop keeps the main GUI responsive while pausing analysis until this window
    closes. "Next figure ▶" advances; "Skip remaining" cancels later previews.

    The dialog does NOT own the figure: the caller keeps it alive during
    ``exec_()`` and the plotting code's ``plt.close(fig)`` frees it afterward, so
    detaching the canvas here avoids double-close issues.
    """

    _skip_rest = False        # set True by "Skip remaining" for this cell run

    def __init__(self, fig, title="Figure", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(False)
        # On Windows an unowned modal dialog can open behind the main GUI. Keep
        # previews above their owner so a running analysis never appears hung
        # while waiting for an invisible dialog to close.
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        from matplotlib.backends.backend_qt5agg import (
            FigureCanvasQTAgg, NavigationToolbar2QT)
        self._fig = fig
        v = QVBoxLayout(self)
        self._canvas = FigureCanvasQTAgg(fig)
        self._toolbar = NavigationToolbar2QT(self._canvas, self)
        v.addWidget(self._toolbar)
        v.addWidget(self._canvas, stretch=1)
        self._canvas.draw_idle()

        row = QHBoxLayout()
        row.addStretch(1)
        self._skip_button = QPushButton("Skip remaining")
        self._skip_button.setAutoDefault(False)
        self._skip_button.clicked.connect(self._skip)
        row.addWidget(self._skip_button)
        self._next_button = QPushButton("Next figure ▶")
        # Never make this the dialog default: the key/mouse event that launched
        # the analysis step can otherwise carry into the nested modal event loop
        # and accept the preview before Windows paints it.
        self._next_button.setAutoDefault(False)
        self._next_button.setDefault(False)
        self._next_button.clicked.connect(self._next)
        row.addWidget(self._next_button)
        v.addLayout(row)

        # Ignore accidental accept events during the opening transition. The
        # buttons become available once the dialog has had time to paint.
        self._can_close = False
        self._skip_button.setEnabled(False)
        self._next_button.setEnabled(False)
        self._allow_accept = False
        QTimer.singleShot(750, self._enable_actions)

        # Size to the figure's rendered size (bounded), plus toolbar/buttons.
        try:
            w_in, h_in = fig.get_size_inches()
            dpi = fig.get_dpi()
            fw, fh = int(w_in * dpi), int(h_in * dpi)
        except Exception:
            fw, fh = 900, 650
        self.resize(max(min(fw + 40, 1500), 480),
                    max(min(fh + 130, 1050), 380))

    def _detach(self):
        """Release the figure from the canvas so plt.close(fig) is safe."""
        try:
            self._canvas.setParent(None)
            self._canvas.figure = None
        except Exception:
            pass

    def _skip(self):
        if not self._can_close:
            return
        QtFigureDialog._skip_rest = True
        self._allow_accept = True
        self.done(QDialog.Accepted)

    def _next(self):
        if self._can_close:
            self._allow_accept = True
            self.done(QDialog.Accepted)

    def _enable_actions(self):
        self._can_close = True
        self._skip_button.setEnabled(True)
        self._next_button.setEnabled(True)
        self._canvas.setFocus(Qt.OtherFocusReason)

    def accept(self):
        """Ignore generic Qt acceptance; only our explicit buttons may close."""
        return

    def done(self, r):
        # QDialog/default-button/key propagation can call accept()/done(1)
        # without a visible user action. Never allow that path to close a
        # preview. _next() and _skip() set the one-shot authorization first.
        if r == QDialog.Accepted and not self._allow_accept:
            return
        self._allow_accept = False
        self._detach()
        super().done(r)


def close_all_qt_figures():
    """Close any lingering preview dialog (used on GUI exit / namespace reset)."""
    for win in list(_QT_FIGURE_WINDOWS):
        try:
            win.close()
        except Exception:
            pass
    _QT_FIGURE_WINDOWS.clear()


class MatplotlibPreviewPatch:
    """Preview figures in interactive Qt dialogs; keep saving via matplotlib.

    The plotting helpers end with ``save_figure_multi(...)`` (matplotlib SVG/PNG,
    gated on ``save_figures``) then ``if preview: plt.show(block=True)`` and
    ``plt.close(fig)``. A blocking ``plt.show`` inside the GUI's running Qt loop
    doesn't display. For the duration of a cell run, when ``preview_figures`` is
    truthy this patch replaces ``plt.show`` so that instead of matplotlib drawing
    its own window, it embeds the LIVE figure in an interactive
    :class:`QtFigureDialog` (pan/zoom toolbar) shown one at a time. A local
    :class:`QEventLoop` pauses the analysis while leaving the main GUI responsive;
    closing the window or clicking Next releases that loop, then the next
    analysis-level ``plt.show`` creates the next preview. Saving is untouched.

    When preview is off, ``plt.show`` is a harmless no-op (headless) and
    ``plt.close`` is normal.
    """

    def __init__(self, ns, log_fn):
        self._ns = ns
        self._log = log_fn
        self._orig_show = None

    def __enter__(self):
        self._orig_show = plt.show
        preview_on = bool(self._ns.get("preview_figures"))
        log = self._log
        QtFigureDialog._skip_rest = False    # fresh per cell run

        def _show(*_a, **_k):
            if not preview_on or QtFigureDialog._skip_rest:
                return                       # headless / user skipped the rest
            try:
                fig = plt.gcf()
                if fig is None or not fig.get_axes():
                    return
                title = (fig._suptitle.get_text() if fig._suptitle
                         else f"Figure {fig.number}")
                # Own the preview by the active GUI window. An unparented modal
                # QDialog can be placed behind the main window on Windows even
                # though exec_() starts its event loop successfully.
                parent = QApplication.activeWindow()
                if parent is None:
                    parent = next(
                        (w for w in QApplication.topLevelWidgets()
                         if isinstance(w, MainWindow) and w.isVisible()), None)
                dlg = QtFigureDialog(fig, title=title or "Figure", parent=parent)
                wait_loop = QEventLoop()
                _QT_FIGURE_WINDOWS.append(dlg)
                def _finished(result, _dlg=dlg, _title=title):
                    try:
                        _QT_FIGURE_WINDOWS.remove(_dlg)
                    except ValueError:
                        pass
                    log(f"[preview] closed: {_title!r} (result={result})")
                    wait_loop.quit()
                dlg.finished.connect(_finished)
                dlg.show()
                dlg.raise_()
                dlg.activateWindow()
                QApplication.processEvents()
                log(f"[preview] shown: {title!r} "
                    "(interactive; close or click Next for the next figure)")
                if dlg.isVisible():
                    wait_loop.exec_()
            except Exception as _e:          # never let preview break a run
                log(f"[preview] Qt preview failed ({_e})")

        plt.show = _show
        # plt.close is left as-is: the dialog detaches the canvas on close, so the
        # plotting code's plt.close(fig) right after safely frees the figure.
        return self

    def __exit__(self, *exc):
        if self._orig_show is not None:
            plt.show = self._orig_show
        return False


class IntrinsicPreviewDialog(QDialog):
    """Embedded per-cell intrinsic preview: Vm trace + one combined form.

    Replaces the package's ``intrinsic_plotting_preview`` when running under the
    GUI. The package version calls ``pg.exec()`` — a BLOCKING nested Qt loop —
    which deadlocks the already-running GUI (the "Not Responding" freeze). This
    dialog instead renders the trace inline and gathers all the per-cell answers
    (Include? / neuron type / height / R current step) in a single form, driven
    by ``QDialog.exec_()`` (a proper modal loop that keeps the main window
    responsive). One dialog per cell in the pre-check loop.

    Collected values map back to the package's call sites:
      * returns ``(user_ans, cell_type, height)`` exactly like the original;
      * stashes the R current step (pA) so the verbatim ``input('...which
        current step...')`` that follows is answered per cell (see
        ``install_intrinsic_preview``).
    """

    def __init__(self, data, sample_rate, cell_no, default_step=-200, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Cell {cell_no} — intrinsic preview")
        self.setModal(True)
        self.resize(900, 620)
        self.result_step = default_step
        v = QVBoxLayout(self)

        # --- embedded Vm trace ---
        if pg is not None:
            pw = pg.PlotWidget(title=f"Cell {cell_no}: intrinsic data")
            t = np.arange(len(data)) / float(sample_rate)
            pw.plot(t, np.asarray(data), pen='w')
            pw.setLabel('left', 'Vm (mV)')
            pw.setLabel('bottom', 'Time', units='s')
            pw.showGrid(x=True, y=True)
            v.addWidget(pw, stretch=1)
        else:                              # pragma: no cover - pg missing
            v.addWidget(QLabel("(pyqtgraph unavailable — trace not shown)"))

        # --- combined per-cell form ---
        form = QGroupBox("This cell")
        grid = QGridLayout(form)
        self.include = QCheckBox("Include this cell in the dataset")
        self.include.setChecked(True)
        grid.addWidget(self.include, 0, 0, 1, 2)
        grid.addWidget(QLabel("Neuron type (MSN / CIN / FSI …)"), 1, 0)
        self.ctype = QLineEdit("MSN")
        grid.addWidget(self.ctype, 1, 1)
        grid.addWidget(QLabel("Height for this cell"), 2, 0)
        self.height = QLineEdit("")
        grid.addWidget(self.height, 2, 1)
        grid.addWidget(QLabel("R current step (pA)"), 3, 0)
        self.step = QLineEdit(str(default_step))
        self.step.setPlaceholderText(str(default_step))
        grid.addWidget(self.step, 3, 1)
        v.addWidget(form)

        # Grey out type/height/step when "Include" is unchecked.
        self.include.toggled.connect(self._sync_enabled)
        self._sync_enabled(self.include.isChecked())

        bb = QDialogButtonBox()
        bb.addButton("Next cell ▶", QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)

    def _sync_enabled(self, on):
        self.ctype.setEnabled(on)
        self.height.setEnabled(on)
        self.step.setEnabled(on)

    def values(self):
        """Return ((user_ans, cell_type, height), r_step)."""
        if not self.include.isChecked():
            return ("NO", None, None), self.result_step
        ctype = self.ctype.text().strip().upper() or "MSN"
        try:
            height = float(self.height.text().strip())
        except ValueError:
            height = 0.0
        try:
            step = int(float(self.step.text().strip())) if self.step.text().strip() \
                else self.result_step
        except ValueError:
            step = self.result_step
        return ("YES", ctype, height), step


def install_intrinsic_preview(ns, gui_input, parent=None):
    """Install a GUI ``intrinsic_plotting_preview`` into the namespace.

    The replacement shows :class:`IntrinsicPreviewDialog` (embedded trace + one
    combined form) instead of the package's blocking ``pg.exec()`` popup, and
    queues each cell's R current step so the verbatim ``input('...which current
    step...')`` that runs right after is answered per cell. ``gui_input`` is the
    session :class:`GuiInput` shim; we register a dynamic answerer on it.
    """
    state = {"cell_no": 0, "steps": []}   # steps: FIFO of chosen R-steps (pA)

    def _preview(data, sample_rate):
        state["cell_no"] += 1
        dlg = IntrinsicPreviewDialog(data, sample_rate, state["cell_no"],
                                     default_step=-200, parent=parent)
        dlg.exec_()                       # responsive modal loop (no freeze)
        (ans, ctype, height), step = dlg.values()
        if ans == "YES":
            state["steps"].append(step)   # consumed by the input() shim below
        return ans, ctype, height

    ns["intrinsic_plotting_preview"] = _preview
    # Teach the input shim to answer the per-cell R-step prompt from the queue.
    gui_input.set_dynamic("which current step",
                          lambda: str(state["steps"].pop(0))
                          if state["steps"] else "-200")


# Overlay colors for behavior tone/trial bars (RGBA), matching the package.
_BEHAVIOR_BAR = {
    'Go':          (255, 0, 0, 90),
    'NoGo':        (0, 255, 0, 90),
    'CatchTrial':  (128, 0, 128, 90),
    'CatchGo':     (128, 0, 128, 90),
    'CatchNoGo':   (128, 0, 128, 90),
    'Tone':        (150, 150, 150, 90),
}


class BehaviorPreviewDialog(QDialog):
    """Embedded per-sweep behavior-ephys preview + one combined form.

    Replaces the package's ``Behavior_ephys_preview`` (Step 5, "Read ws file -
    Sound"), which calls ``pg.exec()`` — the same blocking nested Qt loop that
    freezes the GUI. Renders the Vm/LFP/Licks panels inline (with the Go/NoGo/
    Catch/Tone overlay bars) and gathers EVERY per-sweep prompt in one form:

      * Include this sweep?            -> maps to the package's ``user_ans``;
      * Onset / Offset (s)             -> the trim window (``start_ans``/``end_ans``);
      * Remove other sweeps of cell?   -> the follow-up ``input()`` on reject;
      * Keep LFP data?                 -> the follow-up ``input()`` on accept.

    ``values()`` returns ``((user_ans, onset, offset), remove_other, keep_lfp)``.
    Driven by ``QDialog.exec_()`` (responsive modal loop) — no freeze.
    """

    def __init__(self, data, sample_rate, pulse_frame, sweep_type,
                 sweep_no, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Sweep {sweep_no} — behavior preview ({sweep_type})")
        self.setModal(True)
        self.resize(1000, 780)
        self._tmax = 0.0
        v = QVBoxLayout(self)

        # --- embedded multi-panel ephys trace with overlay bars ---
        if pg is not None:
            glw = pg.GraphicsLayoutWidget()
            try:
                pulse = list(pulse_frame['Wavesurfer'])
                tone = list(pulse_frame['state_id'])
            except Exception:
                pulse, tone = [], []
            first = None
            for i, (name, ephys) in enumerate(data.items()):
                color = {'Vm': 'w', 'LFP': 'c', 'Licks': 'y'}.get(name, 'g')
                unit = {'Vm': 'mV', 'LFP': 'uV', 'Licks': 'V'}.get(name, 'a.u.')
                tx = np.arange(len(ephys)) / float(sample_rate)
                self._tmax = max(self._tmax, float(tx[-1]) if len(tx) else 0.0)
                p = glw.addPlot(title=name)
                if first is None:
                    first = p
                else:
                    p.setXLink(first)
                p.plot(tx, np.asarray(ephys), pen=color)
                p.setLabel('left', name, units=unit)
                p.showGrid(x=True, y=True)
                for idx, pv in enumerate(pulse):
                    if pv is None or (isinstance(pv, float) and np.isnan(pv)):
                        continue
                    s0 = pv / float(sample_rate)
                    bar = _BEHAVIOR_BAR.get(tone[idx] if idx < len(tone) else None,
                                            (150, 150, 150, 90))
                    p.addItem(pg.LinearRegionItem(
                        values=[s0, s0 + 0.1], brush=pg.mkBrush(bar),
                        pen=pg.mkPen(None), movable=False))
                glw.nextRow()
            v.addWidget(glw, stretch=1)
        else:                              # pragma: no cover
            v.addWidget(QLabel("(pyqtgraph unavailable — trace not shown)"))

        # --- combined per-sweep form ---
        form = QGroupBox("This sweep")
        grid = QGridLayout(form)
        self.include = QCheckBox("Include this sweep in the dataset")
        self.include.setChecked(True)
        grid.addWidget(self.include, 0, 0, 1, 2)
        grid.addWidget(QLabel("Onset time (s)"), 1, 0)
        self.onset = QLineEdit("0")
        grid.addWidget(self.onset, 1, 1)
        grid.addWidget(QLabel("Offset time (s)"), 2, 0)
        self.offset = QLineEdit(f"{self._tmax:.4f}")
        self.offset.setPlaceholderText(f"{self._tmax:.4f}")
        grid.addWidget(self.offset, 2, 1)
        grid.addWidget(QLabel("Keep LFP data for this sweep?"), 3, 0)
        self.keep_lfp = QComboBox(); self.keep_lfp.addItems(["YES", "NO"])
        grid.addWidget(self.keep_lfp, 3, 1)
        grid.addWidget(QLabel("If excluded: remove other sweeps of this cell?"), 4, 0)
        self.remove_other = QComboBox(); self.remove_other.addItems(["NO", "YES"])
        grid.addWidget(self.remove_other, 4, 1)
        v.addWidget(form)

        # Enable the include-only fields vs the exclude-only field.
        self.include.toggled.connect(self._sync_enabled)
        self._sync_enabled(self.include.isChecked())

        bb = QDialogButtonBox()
        bb.addButton("Next sweep ▶", QDialogButtonBox.AcceptRole)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)

    def _sync_enabled(self, on):
        self.onset.setEnabled(on)
        self.offset.setEnabled(on)
        self.keep_lfp.setEnabled(on)
        self.remove_other.setEnabled(not on)

    def values(self):
        """Return ((user_ans, onset, offset), remove_other, keep_lfp)."""
        if not self.include.isChecked():
            return ("NO", None, None), self.remove_other.currentText(), "YES"
        try:
            onset = float(self.onset.text().strip() or 0.0)
        except ValueError:
            onset = 0.0
        try:
            offset = float(self.offset.text().strip()) if self.offset.text().strip() \
                else self._tmax
        except ValueError:
            offset = self._tmax
        if self._tmax and offset > self._tmax:     # clamp like the package does
            offset = self._tmax
        return ("YES", onset, offset), "NO", self.keep_lfp.currentText()


def install_behavior_preview(ns, gui_input, parent=None):
    """Install a GUI ``Behavior_ephys_preview`` into the namespace.

    Shows :class:`BehaviorPreviewDialog` (embedded trace + one combined form)
    instead of the package's blocking ``pg.exec()`` popup, and QUEUES the two
    per-sweep follow-up answers so the verbatim ``input()`` calls that run after
    each preview ("Remove other sweeps of this cell?" and "Keep LFP data for this
    sweep?") are answered per sweep. Returns the package's
    ``(user_ans, start_ans, end_ans)`` 3-tuple.
    """
    state = {"sweep_no": 0, "remove": [], "keep_lfp": []}

    def _preview(data, sample_rate, pulse_frame, sweep_type):
        state["sweep_no"] += 1
        dlg = BehaviorPreviewDialog(data, sample_rate, pulse_frame, sweep_type,
                                    state["sweep_no"], parent=parent)
        dlg.exec_()
        (ans, onset, offset), remove_other, keep_lfp = dlg.values()
        if ans == "NO":
            state["remove"].append(remove_other)     # -> "Remove other sweeps?"
        else:
            state["keep_lfp"].append(keep_lfp)       # -> "Keep LFP data?"
        return ans, onset, offset

    ns["Behavior_ephys_preview"] = _preview
    gui_input.set_dynamic("remove other sweeps",
                          lambda: state["remove"].pop(0)
                          if state["remove"] else "NO")
    gui_input.set_dynamic("keep lfp data",
                          lambda: state["keep_lfp"].pop(0)
                          if state["keep_lfp"] else "YES")


class ScriptRunner:
    """Owns one script's persistent namespace and executes cells into it."""

    def __init__(self, path):
        self.path = path
        self.cells = parse_cells(path)
        self.defaults = script_defaults(path)   # {name: default-display-text}
        self.ns = None
        self._gui_input = None
        # Analysis-type chosen in the GUI dropdown (None until picked). When set,
        # the settings cell's own ``ANALYSIS_TYPE = ...`` is overridden so the
        # chosen mode drives analysis_folder + the guarded passive cells.
        self.mode_override = None
        self.reset()

    def reset(self):
        """Fresh namespace. ``input`` is replaced via __builtins__ so verbatim
        ``input(...)`` calls resolve to the GUI shim without editing cells."""
        import builtins
        self.ns = {"__name__": "__main__", "__file__": self.path}
        self._gui_input = GuiInput(log_fn=lambda *_: None)
        # Copy builtins and override input. ``QFileDialog`` is NOT seeded into the
        # namespace: cells import it themselves, and we intercept by patching the
        # real class methods during exec (FileDialogPatch), which reaches every
        # import path.
        bi = dict(vars(builtins))
        bi["input"] = self._gui_input
        self.ns["__builtins__"] = bi
        self._file_preset = {}
        self._log_fn = lambda *_a, **_k: None

    def configure_io(self, input_answers, file_preset, log_fn):
        self._gui_input._log = log_fn
        self._gui_input.set_answers(input_answers)
        self._gui_input.clear_dynamic()
        self._file_preset = file_preset or {}
        self._log_fn = log_fn
        # Re-point input's logger and ensure the ns input is our shim.
        self.ns["__builtins__"]["input"] = self._gui_input
        # Replace the package's blocking preview functions with embedded GUI
        # dialogs (fixes the "Not Responding" freeze) and wire the per-cell /
        # per-sweep answerers. Re-installed each run so state is fresh.
        install_intrinsic_preview(self.ns, self._gui_input)
        install_behavior_preview(self.ns, self._gui_input)

    def run_cell(self, cell, log_fn, override_names=None):
        """Exec one cell into the shared namespace. Returns (ok, error_str).

        The real ``QFileDialog`` static methods are patched for the duration of
        the exec so preselected paths from the tab are returned without opening a
        dialog — even if the cell re-imports ``QFileDialog`` itself.

        ``override_names`` — parameter names the user edited on this step's form.
        The matching top-level ``NAME = ...`` assignment in the cell source is
        commented out so the value already placed in the namespace (from the
        form) SURVIVES the cell run and drives the analysis. Only exact-name
        column-0 assignments are touched; everything else runs verbatim.
        """
        source = cell.source
        if override_names:
            source = _comment_out_assignments(source, override_names, log_fn)
        code = compile(source, self.path, "exec")

        class _Tee(io.TextIOBase):
            def write(self, s):
                log_fn(s, raw=True)
                return len(s)

        tee = _Tee()
        try:
            with FileDialogPatch(self._file_preset, log_fn), \
                    QuitGuard(log_fn), \
                    MatplotlibPreviewPatch(self.ns, log_fn), \
                    PyqtgraphExecPatch(log_fn), \
                    contextlib.redirect_stdout(tee), \
                    contextlib.redirect_stderr(tee):
                exec(code, self.ns)
            return True, ""
        except Exception:
            err = traceback.format_exc()
            log_fn("\n" + err, raw=True)
            return False, err

    def preload_setup(self, log_fn=None):
        """Preload PACKAGES + PARAMETER defaults into the namespace at load.

        Execs only the safe import + parameter-assignment lines (see
        :func:`safe_preload_source`) so later cells see ``np``/``pd``/``ws_fs``…
        without popping the file pickers or save prompts. Errors are swallowed
        (best-effort) — the full Step 1 still runs when the user clicks Run.
        """
        log = log_fn or (lambda *_a, **_k: None)
        src = safe_preload_source(self.cells)
        try:
            with QuitGuard(log):
                exec(compile(src, self.path, "exec"), self.ns)
            log("[preload] packages + parameters loaded (no dialogs)")
        except Exception as _e:                    # pragma: no cover
            log(f"[preload] skipped ({_e})")

    def missing_upstream(self, cell):
        """Best-effort hint: names the cell references but the namespace lacks.

        Only flags a curated set of known cross-cell globals so we don't nag on
        every undefined-until-runtime local. A name is considered satisfied if
        the cell assigns it ITSELF (plain, tuple-unpack, augmented, or ``for``
        target) — otherwise the settings cell, which builds h5filepath/dataset
        via ``h5filepath, _ = ...``, would false-positive.
        """
        known = ("final_master_dataset", "dataset_cells", "cell_types_final",
                 "analysis_folder", "base_savedir", "h5filepath", "dataset",
                 "generalinfo", "m_name", "final_dataset")
        # Scan CODE only: drop triple-quoted docstrings, #-comments, AND
        # single-line string literals, so a name mentioned in prose or inside a
        # string (e.g. the section label 'Section 1 — pooled cell dataset') does
        # not count as a reference and trigger a false "missing" warning.
        src = re.sub(r'""".*?"""', "", cell.source, flags=re.S)
        src = re.sub(r"'''.*?'''", "", src, flags=re.S)
        src = re.sub(r"(?m)#.*$", "", src)
        src = re.sub(r'"(?:\\.|[^"\\])*"', '""', src)   # drop "..." contents
        src = re.sub(r"'(?:\\.|[^'\\])*'", "''", src)   # drop '...' contents
        missing = []
        for name in known:
            n = re.escape(name)
            if not re.search(rf"(?<![\w.])({n})(?![\w])", src):
                continue                        # not referenced at all
            # Assigned in THIS cell? Accept plain (a =), tuple-unpack (a, b =),
            # augmented (a +=), and for-loop (for a in / for a, b in) targets.
            assigned = (
                re.search(rf"(?m)^\s*{n}\s*(?:[:+\-*/|&^]?=|,)", src) or
                re.search(rf"(?m)[(,]\s*{n}\s*[,)]\s*=", src) or
                re.search(rf"(?m)^\s*for\s+.*\b{n}\b.*\sin\s", src)
            )
            if assigned:
                continue
            if name not in self.ns:
                missing.append(name)
        return missing


# =====================================================================
# 3. Parameter map  (which params belong to which step)
# =====================================================================
# A parameter is only editable on the STEP (cell) that ASSIGNS it in
# run_analysis.py — that cell both defines and uses the value, so an edit there
# (with the assignment overridden, see _override_assignments) actually changes
# the analysis. On any other step the value is baked in upstream (read-only), so
# we HIDE it there. `_ANALYSIS_PARAM_KIND` = param -> widget kind;
# `_ANALYSIS_PARAM_OWNER` = param -> the cell index that assigns it.
#
# Owner cells (verified against run_analysis.py assignment lines):
#   cell 1 (Step 2, settings block, L89-102): all global params
#   cell 4 (Step 5, SECTION 2.1, L798-804): firstlick_* + FIRSTLICK_* + vm_onset_ylim
#   cell 5 (Step 6, SECTION 2.2, L944-951): spont_lick_xlim + SPONTLICK_*
#   cell 6 (Step 7, SECTION 3.1, L1114): MOVEMENT_ONSET_Z
#   cell 7 (Step 8, SECTION 3.2, L1514-1523): pupil_xlim/vm_onset_xlim/movement_z_*
_ANALYSIS_PARAM_KIND = {
    # global / sampling (settings block)
    "ws_fs": "int", "baseline": "float", "recording": "float",
    "baseline_sec": "float", "recording_sec": "float",
    "lick_threshold": "float", "min_ili_sec": "float",
    "min_trials_per_cell": "int",
    "vm_xlim": "tuple", "vm_ylim": "tuple", "lick_ylim": "tuple",
    "heatmap_vlim": "tuple",
    # passive Whitenoise / Chords (settings block)
    "passive_baseline_sec": "float", "passive_record_sec": "float",
    "passive_stim_dur_sec": "float", "passive_xlim": "tuple",
    "passive_ylim": "tuple", "passive_heatmap_vlim": "tuple",
    # DLC root (settings block)
    "DLC_GOODTRACK_ROOT": "text",
    # passive representative cell selectors — editable ON their own rep steps
    "wn_rep_mouse": "text", "wn_rep_cell": "int", "wn_rep_ctype": "text",
    "ch_rep_mouse": "text", "ch_rep_cell": "int", "ch_rep_ctype": "text",
    # passive movement params — editable ON the movement steps (like §3.2)
    "wn_movement_onset_z": "float", "ch_movement_onset_z": "float",
    "wn_movement_z_ylim": "tuple", "wn_vm_onset_ylim": "tuple",
    "ch_movement_z_ylim": "tuple", "ch_vm_onset_ylim": "tuple",
    "wn_movement_z_xlim": "tuple", "wn_vm_onset_xlim": "tuple",
    "ch_movement_z_xlim": "tuple", "ch_vm_onset_xlim": "tuple",
    # Section 4.5 representative intrinsic cell (GoNoGo)
    "rep_mouse": "text", "rep_cell": "int", "rep_ctype": "text",
    # Section 2.1 (first-lick)
    "firstlick_xlim": "tuple", "FIRSTLICK_WINDOW": "tuple",
    "FIRSTLICK_EXCLUDE_PRE_SEC": "float", "FIRSTLICK_LICK_DEBOUNCE_SEC": "float",
    "vm_onset_ylim": "tuple",
    # Section 2.2 (spontaneous lick)
    "spont_lick_xlim": "tuple", "SPONTLICK_BASELINE_WIN": "tuple",
    "SPONTLICK_TONE_PRE_SEC": "float", "SPONTLICK_TONE_POST_SEC": "float",
    # Section 3.1 (movement datasets)
    "MOVEMENT_ONSET_Z": "float",
    # Section 3.2 (movement viz)
    "pupil_xlim": "tuple", "vm_onset_xlim": "tuple", "movement_z_ylim": "tuple",
    "movement_z_heatmap_vlim": "tuple", "vm_onset_heatmap_vlim": "tuple",
}

_ANALYSIS_PARAM_OWNER = {
    # cell 1 = settings step (global params)
    "ws_fs": 1, "baseline": 1, "recording": 1, "baseline_sec": 1,
    "recording_sec": 1, "lick_threshold": 1, "min_ili_sec": 1,
    "min_trials_per_cell": 1, "vm_xlim": 1, "vm_ylim": 1, "lick_ylim": 1,
    "heatmap_vlim": 1,
    # cell 1 = settings step (passive params too)
    "passive_baseline_sec": 1, "passive_record_sec": 1,
    "passive_stim_dur_sec": 1, "passive_xlim": 1, "passive_ylim": 1,
    "passive_heatmap_vlim": 1,
    "DLC_GOODTRACK_ROOT": 1,
    # cell 15 = WN movement step; cell 16 = Chords movement step
    "wn_movement_onset_z": 15, "wn_movement_z_ylim": 15, "wn_vm_onset_ylim": 15,
    "wn_movement_z_xlim": 15, "wn_vm_onset_xlim": 15,
    "ch_movement_onset_z": 16, "ch_movement_z_ylim": 16, "ch_vm_onset_ylim": 16,
    "ch_movement_z_xlim": 16, "ch_vm_onset_xlim": 16,
    # cell 17 = WN representative step; cell 18 = Chords representative step
    "wn_rep_mouse": 17, "wn_rep_cell": 17, "wn_rep_ctype": 17,
    "ch_rep_mouse": 18, "ch_rep_cell": 18, "ch_rep_ctype": 18,
    # cell 4 = SECTION 2.1
    "firstlick_xlim": 4, "FIRSTLICK_WINDOW": 4, "FIRSTLICK_EXCLUDE_PRE_SEC": 4,
    "FIRSTLICK_LICK_DEBOUNCE_SEC": 4, "vm_onset_ylim": 4,
    # cell 5 = SECTION 2.2
    "spont_lick_xlim": 5, "SPONTLICK_BASELINE_WIN": 5,
    "SPONTLICK_TONE_PRE_SEC": 5, "SPONTLICK_TONE_POST_SEC": 5,
    # cell 6 = SECTION 3.1
    "MOVEMENT_ONSET_Z": 6,
    # cell 7 = SECTION 3.2
    "pupil_xlim": 7, "vm_onset_xlim": 7, "movement_z_ylim": 7,
    "movement_z_heatmap_vlim": 7, "vm_onset_heatmap_vlim": 7,
    # cell 11 = SECTION 4.5 representative intrinsic cell (GoNoGo)
    "rep_mouse": 11, "rep_cell": 11, "rep_ctype": 11,
}

# Prompt-substring -> (form label, widget kind, default). Used to build the
# per-tab "answers" form for cells containing input() calls. The substring is
# matched case-insensitively against the real prompt at runtime.
_INPUT_FORMS = {
    "save figures": ("Save figures?", "yesno", "YES"),
    "svg?": ("Save SVG?", "yesno", "NO"),
    "png?": ("Save PNG?", "yesno", "NO"),
    "preview figures": ("Preview figures?", "yesno", "NO"),
    "qc samples to preview": (
        "QC samples to preview (number or ALL)", "text", "5"),
    "current injection range to plot": (
        "Current injection range (pA; MIN:MAX or ALL)", "text", "ALL"),
    "optopatch time range to plot": (
        "Optopatch time range (seconds; START:END or ALL)", "text", "ALL"),
    "cell type(s) to analyze": ("Cell type(s) (e.g. D1,D2 or ALL)", "text", "ALL"),
    "bandpass filter the lfp": ("Bandpass filter LFP?", "yesno", "NO"),
    "low-cut frequency": ("LFP low-cut (Hz)", "text", "4"),
    "high-cut frequency": ("LFP high-cut (Hz)", "text", "12"),
    "which current step": ("Membrane-R current step (pA)", "text", "-200"),
    "remove other sweeps": ("Remove other sweeps of this cell?", "yesno", "NO"),
    "keep lfp data": ("Keep LFP data for this sweep?", "yesno", "YES"),
    "convert old-format bonsai": ("Convert OLD Bonsai folders?", "yesno", "NO"),
}


def _params_for_cell(script_basename, cell_index):
    """Params EDITABLE on this step = those whose owning cell IS this cell.

    Returns ``{param: (ns_name, kind)}`` for the parameters that this cell
    assigns (and therefore can actually change). Only applies to
    ``run_analysis.py``; other scripts get no auto param form. Params owned by a
    different cell are hidden here because editing them would have no effect
    (they're baked in when their owning step ran).
    """
    if script_basename != "run_analysis.py":
        return {}
    out = {}
    for name, owner in _ANALYSIS_PARAM_OWNER.items():
        if owner == cell_index:
            out[name] = (name, _ANALYSIS_PARAM_KIND[name])
    return out


# Match a top-level ``name = <literal>`` assignment (not indented, no augmented
# assign). Captures the RHS up to a trailing comment / newline.
_ASSIGN_RE = re.compile(r"^([A-Za-z_]\w*)\s*=\s*([^#\n]+?)\s*(?:#.*)?$")


def _comment_out_assignments(source, names, log_fn=None):
    """Comment out the first top-level ``NAME = ...`` for each name in ``names``.

    Lets a user's form value (already placed in the namespace) survive the cell's
    own verbatim reassignment. Only a column-0 ``NAME =`` (plain assignment, not
    ``==``/``+=``/attribute/index) is commented, and only its first occurrence.
    Multi-line RHS (unclosed brackets) continuation lines are commented too so
    the result stays valid. Returns the (possibly modified) source string.
    """
    log = log_fn or (lambda *_a, **_k: None)
    want = set(names or ())
    if not want:
        return source
    lines = source.splitlines(keepends=True)
    done = set()
    i = 0
    while i < len(lines):
        ln = lines[i]
        m = re.match(r"^([A-Za-z_]\w*)\s*=(?!=)", ln)
        if m and m.group(1) in want and m.group(1) not in done:
            name = m.group(1)
            done.add(name)
            # comment this line + any bracket-continuation lines
            opens = ln.count("(") + ln.count("[") + ln.count("{")
            closes = ln.count(")") + ln.count("]") + ln.count("}")
            lines[i] = "# [GUI-override] " + ln
            while opens > closes and i + 1 < len(lines):
                i += 1
                opens += lines[i].count("(") + lines[i].count("[") + lines[i].count("{")
                closes += lines[i].count(")") + lines[i].count("]") + lines[i].count("}")
                lines[i] = "# [GUI-override] " + lines[i]
            log(f"[param] override {name} — using the form value, not the "
                f"cell's default")
        i += 1
    return "".join(lines)


def script_defaults(path):
    """Scan a script's source for top-level ``name = literal`` assignments and
    return ``{name: default_display_text}``.

    Used to PRE-FILL the parameter fields with the values the code actually
    defaults to, so the form shows (and lets you edit) the real current
    settings. The FIRST top-level assignment of a name wins (that's the one the
    settings block establishes before later cells reference it). Values are
    stored as the source text (e.g. ``'(-0.2, 1.0)'``) trimmed for display.
    """
    out = {}
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return out
    for ln in lines:
        if ln[:1].isspace():                    # indented -> not a top-level def
            continue
        m = _ASSIGN_RE.match(ln)
        if not m:
            continue
        name, rhs = m.group(1), m.group(2).strip()
        if name in out:                         # keep the first (settings) value
            continue
        # Skip a MULTI-LINE assignment: if the first line's RHS has more opening
        # than closing brackets (e.g. ``NAME = (`` starting an implicit string
        # concat / multi-line tuple), we'd capture only a partial value like "(".
        # Don't record a default for it — let the field stay empty/placeholder.
        _opens = rhs.count("(") + rhs.count("[") + rhs.count("{")
        _closes = rhs.count(")") + rhs.count("]") + rhs.count("}")
        if _opens > _closes:
            continue
        # Present tuples without the enclosing parens for a tidier field.
        disp = rhs
        if disp.startswith("(") and disp.endswith(")"):
            disp = disp[1:-1].strip()
        else:
            # Present a STRING literal as its actual value (so a text field shows
            # the path, not r"...". Handles r/R/f/F/b/B prefixes + ' or " quotes).
            _mstr = re.match(r'^[rRfFbB]{0,2}(["\'])(.*)\1$', disp)
            if _mstr:
                disp = _mstr.group(2)
        out[name] = disp
    return out


# Substrings that mark an interactive / picker-dependent line we must NOT run at
# preload time (they pop dialogs or need the picked h5 path).
_PRELOAD_SKIP = (
    "QFileDialog", "QApplication", "input(", "merge_h5_files", "os.makedirs",
    "getExistingDirectory", "getOpenFileNames", "base_savedir",
    "analysis_folder", "_default_savedir", "final_master_dataset",
    "print(", "SAVE_KW", "save_answer", "save_figures", "save_svg", "save_png",
    "preview_figures", "h5filepath",
)


def safe_preload_source(cells, n_cells=2):
    """Build a source string that preloads PACKAGES + PARAMETERS only.

    Scans the first ``n_cells`` cells (imports + USER SETTINGS live there) and
    keeps only lines that are safe to run at load with no user input:
      * ``import`` / ``from ... import`` statements;
      * top-level simple assignments (``name = literal``) that don't touch any
        interactive / picker-dependent machinery (see ``_PRELOAD_SKIP``).
    File pickers, ``input()`` prompts, and the h5 load are left out — those run
    only when the user clicks Run on Step 1. Continuation lines of a kept
    assignment (e.g. a tuple spanning lines) are included; ``#%%`` markers and
    comments are dropped.
    """
    keep = []
    for cell in cells[:n_cells]:
        lines = cell.source.splitlines()
        i = 0
        while i < len(lines):
            ln = lines[i]
            indented = bool(ln[:1].isspace())        # only column-0 statements
            # top-level imports (may be parenthesized/multiline)
            if not indented and re.match(r"^(import|from)\s", ln):
                keep.append(ln)
                if "(" in ln and ")" not in ln:          # multiline import
                    i += 1
                    while i < len(lines):
                        keep.append(lines[i])
                        if ")" in lines[i]:
                            break
                        i += 1
                i += 1
                continue
            # top-level simple assignment, safe (no interactive markers)
            m = re.match(r"^([A-Za-z_]\w*)\s*=\s*(.+)$", ln)
            if m and not indented \
                    and not any(tok in ln for tok in _PRELOAD_SKIP):
                keep.append(ln)
                # include continuation lines of an unclosed (...)/[.../{...}
                opens = ln.count("(") + ln.count("[") + ln.count("{")
                closes = ln.count(")") + ln.count("]") + ln.count("}")
                while opens > closes and i + 1 < len(lines):
                    i += 1
                    keep.append(lines[i])
                    opens += lines[i].count("(") + lines[i].count("[") + lines[i].count("{")
                    closes += lines[i].count(")") + lines[i].count("]") + lines[i].count("}")
            i += 1
    return "\n".join(keep) + "\n"


# =====================================================================
# 4. Per-tab UI
# =====================================================================
class CellTab(QWidget):
    def __init__(self, runner, cell, step_no=None, run_label="▶ Run cell",
                 head_prefix="Step"):
        super().__init__()
        self.runner = runner
        self.cell = cell
        self.step_no = step_no if step_no is not None else cell.index
        self.run_label = run_label          # text on this section's Run button
        self.head_prefix = head_prefix      # "Step" normally; "Sub-step" merged
        self._param_widgets = {}     # ns_name -> (widget, kind)
        self._input_widgets = {}     # prompt-substring -> (widget, kind)
        self._file_widgets = {}      # kind -> QLineEdit
        self._build()

    # ---- persistence key -----------------------------------------------
    @property
    def layout_key(self):
        """Stable per-step key for saving/restoring this tab's dock layout."""
        return f"{os.path.basename(self.runner.path)}::step{self.step_no}"

    def _add_dock(self, title, widget, area, obj):
        """Wrap ``widget`` in a movable/floatable QDockWidget and add it."""
        dock = QDockWidget(title, self._host)
        dock.setObjectName(obj)
        dock.setFeatures(QDockWidget.DockWidgetMovable
                         | QDockWidget.DockWidgetFloatable
                         | QDockWidget.DockWidgetClosable)
        dock.setWidget(widget)
        self._host.addDockWidget(area, dock)
        self._docks.append(dock)
        return dock

    # ---- widget construction -------------------------------------------
    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        self._docks = []

        # -- fixed top strip: head + Run button + status (always visible) --
        head = QLabel(f"<b>{self.head_prefix} {self.step_no}</b> — {self.cell.title}"
                      + ("  <span style='color:#c00'>[exploratory tail — may "
                         "error]</span>" if self.cell.risky else ""))
        head.setTextFormat(Qt.RichText)
        outer.addWidget(head)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton(self.run_label)
        self.run_btn.clicked.connect(self.run)
        run_row.addWidget(self.run_btn)
        self.status = QLabel("● not run")
        self.status.setStyleSheet("color:#888")
        run_row.addWidget(self.status)
        run_row.addStretch(1)
        outer.addLayout(run_row)

        # -- dock host: every box below is a draggable/floatable QDockWidget --
        self._host = QMainWindow()
        self._host.setDockNestingEnabled(True)
        self._host.setDockOptions(QMainWindow.AnimatedDocks
                                  | QMainWindow.AllowNestedDocks
                                  | QMainWindow.AllowTabbedDocks)
        # A minimal invisible central widget so docks fill the host.
        _center = QWidget()
        _center.setMaximumSize(0, 0)
        self._host.setCentralWidget(_center)
        outer.addWidget(self._host, stretch=1)

        # Parameters dock (left) — only the params THIS cell owns/can change.
        params = _params_for_cell(os.path.basename(self.runner.path),
                                  self.cell.index)
        if params:
            gb = QWidget()
            grid = QGridLayout(gb)
            for r, (label, (ns_name, kind)) in enumerate(params.items()):
                grid.addWidget(QLabel(label), r, 0)
                default = self.runner.defaults.get(ns_name)
                w = self._make_param_widget(kind, default)
                grid.addWidget(w, r, 1)
                self._param_widgets[ns_name] = (w, kind)
            self._add_dock("Parameters (editable on this step)", gb,
                           Qt.LeftDockWidgetArea, "dock_params")

        # Files / folders dock (left).
        kinds = self.cell.dialog_kinds()
        if kinds:
            gb = QWidget()
            grid = QGridLayout(gb)
            for r, kind in enumerate(kinds):
                lbl = {"open": "Input file(s)", "dir": "Folder",
                       "save": "Save-as file"}[kind]
                grid.addWidget(QLabel(lbl), r, 0)
                le = QLineEdit()
                le.setMinimumWidth(280)
                grid.addWidget(le, r, 1)
                btn = QPushButton("Browse…")
                btn.clicked.connect(lambda _c, k=kind, e=le: self._browse(k, e))
                grid.addWidget(btn, r, 2)
                self._file_widgets[kind] = le
            self._add_dock("Files / folders", gb, Qt.LeftDockWidgetArea,
                           "dock_files")

        # Prompts dock (left).
        if self.cell.has_input():
            forms = self._input_forms_for_cell()
            if forms:
                gb = QWidget()
                grid = QGridLayout(gb)
                for r, (sub, (label, kind, default)) in enumerate(forms.items()):
                    grid.addWidget(QLabel(label), r, 0)
                    if kind == "yesno":
                        w = QComboBox()
                        w.addItems(["", "YES", "NO"])
                        w.setCurrentText(default)
                    else:
                        w = QLineEdit(default)
                    grid.addWidget(w, r, 1)
                    self._input_widgets[sub] = (w, kind)
                self._add_dock("Prompts (leave blank to be asked live)", gb,
                               Qt.LeftDockWidgetArea, "dock_prompts")

        # Excluded mice/cells dock (Analysis Steps 4-8 only).
        self._excl_mice = self._excl_cells = None
        if self._wants_exclusion_dock():
            self._add_dock("Excluded mice / cells", self._build_exclusion_widget(),
                           Qt.LeftDockWidgetArea, "dock_exclude")

        # Source dock (bottom).
        self.src = QPlainTextEdit()
        self.src.setReadOnly(True)
        self.src.setPlainText(self.cell.source)
        self.src.setFont(QFont("Consolas", 9))
        src_dock = self._add_dock("Source (verbatim)", self.src,
                                  Qt.BottomDockWidgetArea, "dock_source")

        # Output-log dock (bottom, tabbed with source).
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(QFont("Consolas", 9))
        log_dock = self._add_dock("Output log", self.log,
                                  Qt.BottomDockWidgetArea, "dock_log")
        self._host.tabifyDockWidget(src_dock, log_dock)
        log_dock.raise_()                    # show the log by default

        # Restore this step's saved arrangement, if any.
        self._restore_layout()

    def _restore_layout(self):
        st = ScriptPanel_LAYOUTS.get(self.layout_key)
        if not st:
            return
        try:
            self._host.restoreState(QByteArray.fromBase64(st.encode("ascii")))
        except Exception:
            pass

    def save_layout(self):
        """Store this tab's current dock arrangement into the shared map."""
        try:
            st = bytes(self._host.saveState().toBase64()).decode("ascii")
            ScriptPanel_LAYOUTS[self.layout_key] = st
        except Exception:
            pass

    def reset_layout(self):
        """Forget the saved arrangement and rebuild the default docking."""
        ScriptPanel_LAYOUTS.pop(self.layout_key, None)

    # ---- exclusion lists (Analysis Steps 4-8 + passive steps) ----------
    def _wants_exclusion_dock(self):
        """Show the excluded-mice/cells dock on the analysis steps that build a
        dataset: GoNoGo Sections 2-3.2 (cells 3-7) and the passive Whitenoise/
        Chords group + movement + representative cells (13-18). All of them call
        apply_exclusions(), so EXCLUDE_MICE/EXCLUDE_CELLS entered here take effect."""
        return (os.path.basename(self.runner.path) == "run_analysis.py"
                and self.cell.index in (3, 4, 5, 6, 7, 13, 14, 15, 16, 17, 18))

    def _is_section3_cell(self):
        """Section 3.1/3.2 cells (drive SECTION3_/SECTION32_EXCLUDE_MICE too)."""
        return self.cell.index in (6, 7)

    def _build_exclusion_widget(self):
        """Two fields: excluded mice (comma/space) + excluded cells (M:C,…)."""
        w = QWidget()
        grid = QGridLayout(w)
        grid.addWidget(QLabel("Mice (e.g. MTH066, MTH067)"), 0, 0)
        self._excl_mice = QLineEdit(self._prefill_mice())
        self._excl_mice.setPlaceholderText("MTH066, MTH067")
        grid.addWidget(self._excl_mice, 0, 1)
        grid.addWidget(QLabel("Cells (e.g. MTH084:2, MTH101:5)"), 1, 0)
        self._excl_cells = QLineEdit(self._prefill_cells())
        self._excl_cells.setPlaceholderText("MTH084:2, MTH101:5")
        grid.addWidget(self._excl_cells, 1, 1)
        return w

    def _prefill_mice(self):
        """Pre-fill the mice field from the code default (Section-3 tabs use the
        3.1/3.2 exclusion list; others use the global EXCLUDE_MICE)."""
        src = ("SECTION3_EXCLUDE_MICE" if self._is_section3_cell()
               else "EXCLUDE_MICE")
        raw = self.runner.defaults.get(src, "")
        # defaults stores the RHS text (e.g. "['MTH066', 'MTH067']" trimmed of
        # outer parens only) — pull the quoted ids out.
        return ", ".join(re.findall(r"['\"]([A-Za-z0-9_]+)['\"]", str(raw)))

    def _prefill_cells(self):
        raw = self.runner.defaults.get("EXCLUDE_CELLS", "")
        pairs = re.findall(r"\(\s*['\"]([A-Za-z0-9_]+)['\"]\s*,\s*(\d+)\s*\)",
                           str(raw))
        return ", ".join(f"{m}:{c}" for m, c in pairs)

    def _make_param_widget(self, kind, default=None):
        """Build a widget for a parameter, pre-filled with the code's default."""
        if kind == "bool":
            w = QCheckBox()
            if default is not None:
                w.setChecked(str(default).strip().lower() in ("true", "1", "yes"))
            return w
        le = QLineEdit()
        le.setMaximumWidth(180)
        if default is not None:
            le.setText(str(default))
            le.setPlaceholderText(str(default))     # show default even if cleared
        return le

    def _input_forms_for_cell(self):
        """Which known prompt forms actually appear in this cell's source."""
        src = self.cell.source.lower()
        out = {}
        for sub, spec in _INPUT_FORMS.items():
            if sub in src:
                out[sub] = spec
        return out

    def _browse(self, kind, line_edit):
        if kind == "open":
            files, _ = QFileDialog.getOpenFileNames(self, "Select file(s)")
            if files:
                line_edit.setText(";".join(files))
        elif kind == "dir":
            d = QFileDialog.getExistingDirectory(self, "Select folder")
            if d:
                line_edit.setText(d)
        elif kind == "save":
            f, _ = QFileDialog.getSaveFileName(self, "Save as")
            if f:
                line_edit.setText(f)

    # ---- collect form values -> namespace / shims ----------------------
    def _apply_params_to_ns(self):
        """Write the form param values into the namespace; return the set of
        param names that were actually applied (non-blank) so the caller can
        override the cell's own assignment for exactly those names."""
        ns = self.runner.ns
        applied = set()
        for ns_name, (w, kind) in self._param_widgets.items():
            if kind == "bool":
                ns[ns_name] = w.isChecked()
                applied.add(ns_name)
                continue
            raw = w.text().strip()
            if raw == "":
                continue                       # leave existing/default value
            try:
                if kind == "int":
                    ns[ns_name] = int(float(raw))
                elif kind == "float":
                    ns[ns_name] = float(raw)
                elif kind == "tuple":
                    parts = [p for p in re.split(r"[,\s]+", raw.strip("() ")) if p]
                    ns[ns_name] = tuple(float(p) for p in parts)
                else:
                    ns[ns_name] = raw
                applied.add(ns_name)
            except ValueError:
                self._append_log(f"[warn] could not parse {ns_name}={raw!r}\n")
        self._apply_exclusions_to_ns()
        self._applied_params = applied
        return applied

    def _apply_exclusions_to_ns(self):
        """Write the excluded-mice/cells fields into the namespace.

        ``EXCLUDE_MICE`` (list[str]) and ``EXCLUDE_CELLS`` (list[(str,int)]) drive
        the global filter; for the Section-3.1/3.2 tabs the same mouse list is
        also mirrored into ``SECTION3_EXCLUDE_MICE`` / ``SECTION32_EXCLUDE_MICE``
        so those sections exclude the same mice.
        """
        ns = self.runner.ns
        if self._excl_mice is not None:
            mice = [m for m in re.split(r"[,\s]+", self._excl_mice.text().strip())
                    if m]
            ns["EXCLUDE_MICE"] = mice
            if self._is_section3_cell():
                ns["SECTION3_EXCLUDE_MICE"] = list(mice)
                ns["SECTION32_EXCLUDE_MICE"] = list(mice)
        if self._excl_cells is not None:
            cells = []
            for tok in self._excl_cells.text().split(","):
                tok = tok.strip()
                if not tok:
                    continue
                m = re.match(r"^([A-Za-z0-9_]+)\s*[:\s]\s*(\d+)$", tok)
                if m:
                    cells.append((m.group(1), int(m.group(2))))
                else:
                    self._append_log(f"[warn] bad excluded-cell entry {tok!r} "
                                     f"(use MOUSE:CELL)\n")
            ns["EXCLUDE_CELLS"] = cells

    def _collect_input_answers(self):
        answers = {}
        for sub, (w, kind) in self._input_widgets.items():
            val = w.currentText().strip() if isinstance(w, QComboBox) \
                else w.text().strip()
            if val != "":
                answers[sub] = val
        return answers

    def _collect_file_preset(self):
        preset = {}
        for kind, le in self._file_widgets.items():
            txt = le.text().strip()
            if not txt:
                continue
            if kind == "open":
                preset["open"] = [p for p in txt.split(";") if p]
            else:
                preset[kind] = txt
        return preset

    # ---- run -----------------------------------------------------------
    def _append_log(self, s):
        self.log.moveCursor(self.log.textCursor().End)
        self.log.insertPlainText(s)
        self.log.moveCursor(self.log.textCursor().End)
        QApplication.processEvents()

    def _log_fn(self, s, raw=False):
        self._append_log(s if raw else (s + "\n"))

    def run(self):
        self.log.clear()
        missing = self.runner.missing_upstream(self.cell)
        if missing:
            ok = QMessageBox.question(
                self, "Missing upstream state",
                "This cell references "
                + ", ".join(missing)
                + ", which are not in the namespace yet.\n"
                  "Run the earlier cell(s) that create them first?\n\n"
                  "Run this cell anyway?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if ok != QMessageBox.Yes:
                return

        applied = self._apply_params_to_ns()
        # If a GUI analysis-type was chosen, make it win over this cell's own
        # ``ANALYSIS_TYPE = ...`` assignment (settings cell), so analysis_folder
        # and the guarded passive cells follow the dropdown, not the file default.
        if (self.runner.mode_override
                and re.search(r"(?m)^ANALYSIS_TYPE\s*=", self.cell.source)):
            self.runner.ns["ANALYSIS_TYPE"] = self.runner.mode_override
            applied = set(applied) | {"ANALYSIS_TYPE"}
        self.runner.configure_io(
            input_answers=self._collect_input_answers(),
            file_preset=self._collect_file_preset(),
            log_fn=self._log_fn)

        self.status.setText("● running…")
        self.status.setStyleSheet("color:#c80")
        QApplication.processEvents()

        # Override the cell's own ``NAME = ...`` for exactly the params the user
        # edited, so the form value drives the analysis on its owning step.
        ok, _err = self.runner.run_cell(self.cell, self._log_fn,
                                        override_names=applied)
        # Re-apply the form params AFTER the cell runs too (for downstream steps).
        if ok:
            self._apply_params_to_ns()
            self._save_step_params()
        # Matplotlib uses the non-interactive Agg backend in this process.
        # Requested previews were already shown by MatplotlibPreviewPatch as
        # embedded Qt dialogs during run_cell(); calling plt.show() here would
        # only emit "FigureCanvasAgg is non-interactive" and cannot display
        # anything. Let Qt process any pending repaint/status events instead.
        QApplication.processEvents()

        if ok:
            self.status.setText("● ok")
            self.status.setStyleSheet("color:#2a2")
        else:
            self.status.setText("● error")
            self.status.setStyleSheet("color:#c00")

    def _save_step_params(self):
        """Write this step's applied parameters + exclusions to the output dir.

        Saves to ``<analysis_folder>/step_params/Step_<N>_params.json`` so each
        run records exactly the values used. No-op if the output folder isn't in
        the namespace yet (e.g. the settings step hasn't picked a directory)."""
        ns = self.runner.ns
        outdir = ns.get("analysis_folder") or ns.get("base_savedir")
        if not outdir:
            return
        try:
            import json
            pdir = os.path.join(outdir, "step_params")
            os.makedirs(pdir, exist_ok=True)
            rec = {"step": self.step_no, "title": self.cell.title,
                   "cell_index": self.cell.index, "parameters": {}}
            for ns_name, (w, kind) in self._param_widgets.items():
                v = ns.get(ns_name)
                rec["parameters"][ns_name] = (list(v) if isinstance(v, tuple)
                                              else v)
            if self._excl_mice is not None:
                rec["EXCLUDE_MICE"] = ns.get("EXCLUDE_MICE")
                rec["EXCLUDE_CELLS"] = [list(c) for c in ns.get("EXCLUDE_CELLS", [])]
                if self._is_section3_cell():
                    rec["SECTION3_EXCLUDE_MICE"] = ns.get("SECTION3_EXCLUDE_MICE")
            path = os.path.join(pdir, f"Step_{self.step_no}_params.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(rec, fh, indent=2, default=str)
            self._append_log(f"[params] saved this step's parameters -> {path}\n")
        except Exception as _e:                  # never let saving break a run
            self._append_log(f"[params] could not save step params ({_e})\n")


class CombinedTab(QWidget):
    """One tab hosting several cell sections stacked vertically.

    Each section is a full :class:`CellTab` with its OWN Run button, so a section
    runs only its own cell. Used to merge e.g. the intermediate-structure
    Pre-check (Step 2) and Read-Characterization (Step 3) into a single tab while
    keeping a separate Run button per section (Step 2's relabeled "Read
    metafile", Step 3's staying "Run cell"). Exposes ``.run()`` (runs all its
    sections in order, for "Run all steps above") and ``.status`` (reflects the
    combined outcome) so it drops into ScriptPanel's cell_tabs list transparently.
    """

    def __init__(self, sections):
        """``sections``: list of (runner, cell, step_no, run_label)."""
        super().__init__()
        v = QVBoxLayout(self)
        self.status = QLabel("● not run")   # aggregate status for _run_above
        self.sub_tabs = []
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        iv = QVBoxLayout(inner)
        for i, (runner, cell, step_no, run_label) in enumerate(sections):
            sub = CellTab(runner, cell, step_no=step_no, run_label=run_label,
                          head_prefix="Step")
            self.sub_tabs.append(sub)
            iv.addWidget(sub)
            if i < len(sections) - 1:       # divider line between sections
                line = QLabel()
                line.setFrameShape(QLabel.HLine)
                iv.addWidget(line)
        iv.addStretch(1)
        scroll.setWidget(inner)
        v.addWidget(scroll, stretch=1)

    def run(self):
        """Run every section in order (used by 'Run all steps above current')."""
        for sub in self.sub_tabs:
            sub.run()
        # aggregate: error if any sub errored, else ok
        texts = [s.status.text() for s in self.sub_tabs]
        if any("error" in t for t in texts):
            self.status.setText("● error"); self.status.setStyleSheet("color:#c00")
        else:
            self.status.setText("● ok"); self.status.setStyleSheet("color:#2a2")


class ScriptPanel(QWidget):
    """A QTabWidget of CellTabs for one script, plus a control bar."""

    def __init__(self, label, path, autorun_cell0=False, preload_setup=False):
        super().__init__()
        self.runner = ScriptRunner(path)
        self.autorun_cell0 = autorun_cell0
        self.preload_setup = preload_setup
        # Steps are numbered from 1. When cell 0 is auto-run and hidden, the
        # first visible tab (cell 1) is "Step 1"; otherwise cell 0 is "Step 1".
        self._step_offset = 0 if autorun_cell0 else 1
        v = QVBoxLayout(self)

        self.is_analysis = os.path.basename(path) == "run_analysis.py"
        # Cache of already-built tab widgets, keyed so a cell/merge-group is built
        # once and re-shown when the mode changes (keeps namespace + form state).
        self._tab_cache = {}         # key -> (widget, tab_name)

        bar = QHBoxLayout()
        self._head = QLabel()
        bar.addWidget(self._head)
        # Analysis-type dropdown (run_analysis.py only): choosing a type reveals
        # that mode's step tabs and sets ANALYSIS_TYPE in the namespace.
        self.mode_combo = None
        if self.is_analysis:
            bar.addWidget(QLabel("  Analysis type:"))
            self.mode_combo = QComboBox()
            self.mode_combo.addItem("— choose —", "")
            for _mk in ANALYSIS_MODE_ORDER:
                self.mode_combo.addItem(ANALYSIS_MODES[_mk]["label"], _mk)
            self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
            bar.addWidget(self.mode_combo)
        bar.addStretch(1)
        reset = QPushButton("Reset namespace")
        reset.clicked.connect(self._reset_ns)
        bar.addWidget(reset)
        reset_layout = QPushButton("Reset layout")
        reset_layout.clicked.connect(self._reset_layout)
        bar.addWidget(reset_layout)
        run_above = QPushButton("Run all steps above current")
        run_above.clicked.connect(self._run_above)
        bar.addWidget(run_above)
        v.addLayout(bar)

        self.tabs = QTabWidget()
        self.tabs.setTabPosition(QTabWidget.North)
        self.cell_tabs = []          # index-aligned with the SHOWN tabs
        v.addWidget(self.tabs, stretch=1)

        # Initial tab set. Non-analysis panels show every cell (minus an autorun
        # cell 0). The Analysis panel starts with ONLY the merged "Steps 1-3" tab
        # until an analysis type is chosen from the dropdown.
        if self.is_analysis:
            self._populate_tabs(ANALYSIS_INITIAL_CELLS)
        else:
            all_idx = [c.index for c in self.runner.cells
                       if not (autorun_cell0 and c.index == 0)]
            self._populate_tabs(all_idx)

        # Auto-run cell 0 (imports/helpers) at load, without a tab.
        if autorun_cell0:
            self._autorun_setup_cell()
        # Preload packages + parameter defaults (no dialogs) at load.
        elif preload_setup:
            self.runner.preload_setup()
        self._refresh_head()

    # ---- tab construction / mode switching -----------------------------
    def _populate_tabs(self, cell_indices):
        """(Re)build the QTabWidget to show exactly ``cell_indices`` (ordered).

        Cells are wrapped in CellTab / CombinedTab (merge groups from MERGE_CELLS
        are applied only when ALL their cells are in ``cell_indices``). Widgets
        are cached by key so switching modes re-shows the SAME tab objects
        (preserving their forms and the shared namespace).
        """
        want = list(cell_indices)
        want_set = set(want)
        merge_groups = MERGE_CELLS.get(os.path.basename(self.runner.path), [])
        merged_index = {}            # cell_index -> (group, run_label)
        for grp in merge_groups:
            # Only merge if every cell of the group is visible in this mode.
            if all(idx in want_set for idx, _ in grp):
                for idx, run_label in grp:
                    merged_index[idx] = (grp, run_label)

        cells_by_index = {c.index: c for c in self.runner.cells}
        # Detach current tabs (do NOT delete — cached widgets are reused).
        while self.tabs.count():
            self.tabs.removeTab(0)
        self.cell_tabs = []
        emitted_groups = set()
        for cidx in want:
            if cidx not in cells_by_index:
                continue
            cell = cells_by_index[cidx]
            step = cidx + self._step_offset
            if cidx in merged_index:
                grp, _lbl = merged_index[cidx]
                key = ("grp", id(grp))
                if id(grp) in emitted_groups:
                    continue
                emitted_groups.add(id(grp))
                if key not in self._tab_cache:
                    sections = [
                        (self.runner, cells_by_index[idx],
                         idx + self._step_offset, run_label)
                        for idx, run_label in grp
                    ]
                    tab = CombinedTab(sections)
                    steps = [idx + self._step_offset for idx, _ in grp]
                    titles = [cells_by_index[idx].title[:18] for idx, _ in grp]
                    name = ("Steps " + "+".join(str(s) for s in steps)
                            + ": " + " / ".join(titles))
                    self._tab_cache[key] = (tab, name)
                tab, name = self._tab_cache[key]
            else:
                key = ("cell", cidx)
                if key not in self._tab_cache:
                    tab = CellTab(self.runner, cell, step_no=step)
                    title = cell.title[:28] if cell.title else ""
                    name = f"Step {step}: {title}" if title else f"Step {step}"
                    self._tab_cache[key] = (tab, name)
                tab, name = self._tab_cache[key]
            self.cell_tabs.append(tab)
            self.tabs.addTab(tab, name)

    def _on_mode_changed(self, _idx):
        """Analysis-type dropdown handler: set ANALYSIS_TYPE + reveal its steps."""
        mode = self.mode_combo.currentData()
        if not mode:                              # "— choose —": merged Steps 1-3
            self.runner.mode_override = None
            self._populate_tabs(ANALYSIS_INITIAL_CELLS)
            self._refresh_head()
            return
        # Set the mode in the namespace so the guarded #%% cells run their body,
        # and mark it as a user override so the settings cell won't reset it.
        self.runner.ns["ANALYSIS_TYPE"] = mode
        self.runner.mode_override = mode
        self._populate_tabs(list(ANALYSIS_MODES[mode]["cells"]))
        self._refresh_head()

    def _refresh_head(self):
        if self.autorun_cell0:
            note = " — Step 0 (imports) auto-run at load"
        elif self.preload_setup:
            note = " — packages + parameters preloaded at load"
        else:
            note = ""
        if self.is_analysis and self.mode_combo is not None:
            mode = self.mode_combo.currentData()
            if not mode:
                note += " — pick an analysis type to reveal the steps"
            else:
                note += f" — mode: {ANALYSIS_MODES[mode]['label']}"
        self._head.setText(
            f"<b>{os.path.basename(self.runner.path)}</b> "
            f"({len(self.cell_tabs)} steps){note}")

    def _autorun_setup_cell(self):
        """Execute cell 0 into the shared namespace at load (no tab)."""
        cell0 = self.runner.cells[0]
        self.runner.configure_io(input_answers={}, file_preset={},
                                 log_fn=lambda *_a, **_k: None)
        self.runner.run_cell(cell0, log_fn=lambda *_a, **_k: None)

    def _reset_ns(self):
        self.runner.reset()
        close_all_qt_figures()           # drop any open Qt preview windows
        # Re-apply the load-time preloads so packages/params are available again.
        if self.autorun_cell0:
            self._autorun_setup_cell()
        elif self.preload_setup:
            self.runner.preload_setup()
        # Re-apply the chosen analysis mode (preload_setup reset it to default).
        if self.is_analysis and self.mode_combo is not None:
            mode = self.mode_combo.currentData()
            if mode:
                self.runner.ns["ANALYSIS_TYPE"] = mode
        for t in self.cell_tabs:
            # reset the tab's own status chip and, for a CombinedTab, each section
            for chip in [t] + list(getattr(t, "sub_tabs", [])):
                chip.status.setText("● not run")
                chip.status.setStyleSheet("color:#888")
        QMessageBox.information(self, "Namespace reset",
                                "Shared namespace cleared. Re-run from the top.")

    def _run_above(self):
        cur = self.tabs.currentIndex()
        for i in range(cur):
            self.tabs.setCurrentIndex(i)
            self.cell_tabs[i].run()
        self.tabs.setCurrentIndex(cur)

    def _all_celltabs(self):
        """Flatten cell_tabs into the actual CellTab objects (CombinedTab holds
        its sections in .sub_tabs)."""
        out = []
        for t in self.cell_tabs:
            subs = getattr(t, "sub_tabs", None)
            if subs:
                out.extend(subs)
            elif isinstance(t, CellTab):
                out.append(t)
        return out

    def _all_cached_celltabs(self):
        """Every CellTab ever built (shown or hidden), flattening CombinedTabs."""
        out = []
        for tab, _name in self._tab_cache.values():
            subs = getattr(tab, "sub_tabs", None)
            if subs:
                out.extend(subs)
            elif isinstance(tab, CellTab):
                out.append(tab)
        return out

    def save_all_layouts(self):
        """Persist every CellTab's current dock arrangement (into the map)."""
        for t in self._all_cached_celltabs():
            t.save_layout()

    def _reset_layout(self):
        """Forget the current tab's saved dock layout and restore defaults."""
        cur = self.cell_tabs[self.tabs.currentIndex()]
        targets = getattr(cur, "sub_tabs", None) or [cur]
        for t in targets:
            if isinstance(t, CellTab):
                t.reset_layout()
        QMessageBox.information(
            self, "Layout reset",
            "This step's saved panel layout was cleared. Reopen the GUI (or this "
            "step) to see the default arrangement.")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("sippylab — cell runner")
        self.resize(1300, 850)
        top = QTabWidget()
        self._panels = []
        for label, path, autorun_cell0, preload_setup in SCRIPTS:
            if os.path.exists(path):
                panel = ScriptPanel(label, path, autorun_cell0, preload_setup)
                self._panels.append(panel)
                top.addTab(panel, label)
            else:
                ph = QLabel(f"Not found: {path}")
                top.addTab(ph, label + " (missing)")
        self.setCentralWidget(top)

    def closeEvent(self, event):
        """Closing the main window shuts the whole program down.

        A cell may have opened matplotlib figure windows (which also count as
        top-level Qt windows) or left a second QApplication around, so relying on
        "quit on last window closed" isn't enough — close the figures and quit
        the app explicitly. ``QApplication.quit`` may be swallowed by an active
        QuitGuard in some edge case, so call it on the concrete instance and fall
        back to a hard exit.
        """
        # Persist each step's dock arrangement for next launch.
        try:
            for panel in self._panels:
                panel.save_all_layouts()
            save_layouts(ScriptPanel_LAYOUTS)
        except Exception:
            pass
        try:
            plt.close("all")
        except Exception:
            pass
        close_all_qt_figures()           # close the Qt preview windows too
        app = QApplication.instance()
        if app is not None:
            app.closeAllWindows()
            QApplication.quit()          # unpatched here (guard only wraps exec)
        super().closeEvent(event)


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    # Bump the global app font ~+2pt for readability (tabs, labels, buttons).
    _f = app.font()
    _f.setPointSize(_f.pointSize() + 2)
    app.setFont(_f)
    # Ensure closing the last window ends the app; the main window's closeEvent
    # reinforces this even when stray Qt preview windows linger.
    app.setQuitOnLastWindowClosed(True)
    # NOTE: no plt.ion() — the Agg backend is non-interactive on purpose, so
    # matplotlib never opens its own figure windows; previews are Qt-only.
    win = MainWindow()
    win.show()
    rc = app.exec_()
    # Hard-exit so any lingering Qt/matplotlib state or non-daemon helper can't
    # keep python.exe alive after the window is closed.
    sys.exit(rc)


if __name__ == "__main__":
    main()

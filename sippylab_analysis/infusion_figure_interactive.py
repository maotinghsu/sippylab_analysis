"""Interactive unit hover/pin inspection and sample-size legend helpers for group figures."""
from contextlib import contextmanager

import numpy as np


def plural(count, singular, plural_word=None):
    n = int(count)
    word = singular if n == 1 else (plural_word or (singular + "s"))
    return f"{n} {word}"


def format_sample_size(n_units, unit_type="cell", n_mice=None):
    """Format biological unit and mouse sample sizes for group figure legends."""
    n_units = int(n_units)
    n_mice = None if n_mice is None else int(n_mice)
    kind = str(unit_type or "cell").strip().lower()
    if kind.endswith("s") and kind not in {"series"}:
        kind = kind[:-1]
    if kind == "mouse" or kind == "mice":
        return f"n = {plural(n_units, 'mouse', 'mice')}"
    if kind in {"cell", "cell_pair", "cell pair", "recording"}:
        singular = "cell pair" if "pair" in kind else ("recording" if kind == "recording" else "cell")
        text = f"n = {plural(n_units, singular)}"
        if n_mice is not None:
            text += f", {plural(n_mice, 'mouse', 'mice')}"
        return text
    if kind == "trial":
        text = f"n = {plural(n_units, 'trial')}"
        if n_mice is not None:
            text += f", {plural(n_mice, 'mouse', 'mice')}"
        return text
    text = f"n = {plural(n_units, kind)}"
    if n_mice is not None:
        text += f", {plural(n_mice, 'mouse', 'mice')}"
    return text


def series_sample_counts(units, values_getter=None):
    """Count units and distinct mice with at least one finite observation along a series."""
    eligible = []
    for unit in units or ():
        if values_getter is None:
            ok = True
        else:
            arr = np.asarray(values_getter(unit), dtype=float)
            ok = bool(arr.size and np.isfinite(arr).any())
        if ok:
            eligible.append(unit)
    mice = set()
    for unit in eligible:
        if isinstance(unit, dict):
            mouse_id = unit.get("mouse_id")
            if not mouse_id and unit.get("unit"):
                mouse_id = unit["unit"][0]
        elif isinstance(unit, (list, tuple)) and unit:
            mouse_id = unit[0]
        else:
            mouse_id = str(unit) if unit is not None else None
        if mouse_id:
            mice.add(str(mouse_id))
    return len(eligible), len(mice)


def format_unit_identity(item, unit_type="cell", *, extra=None):
    """Build a human-readable Mouse ID / Cell ID / Trial ID hover label (never for static legends)."""
    kind = str(unit_type or "cell").strip().lower()
    if kind.endswith("s"):
        kind = kind[:-1]
    mouse_id = date = cell_id = trial_id = session_id = ""
    if isinstance(item, dict):
        unit_seq = item.get("unit") or ()
        mouse_id = str(item.get("mouse_id") or (unit_seq[0] if len(unit_seq) >= 1 else "") or "").strip()
        date = str(item.get("recording_date") or (unit_seq[1] if len(unit_seq) >= 2 else "") or "").strip()
        raw_cell = item.get("raw_cell_id")
        if raw_cell is None and kind == "cell" and len(unit_seq) >= 3:
            raw_cell = unit_seq[2]
        if raw_cell is not None and str(raw_cell).strip() != "":
            cell_id = str(raw_cell).strip()
        source_rec = item.get("source_recording_id")
        if not source_rec and kind == "trial" and len(unit_seq) >= 3:
            source_rec = unit_seq[2]
        if source_rec:
            trial_id = str(source_rec).strip()
        session_id = str(item.get("session_id") or "").strip()
    elif isinstance(item, (list, tuple)):
        if len(item) >= 1 and item[0] is not None:
            mouse_id = str(item[0]).strip()
        if len(item) >= 2 and item[1] is not None:
            date = str(item[1]).strip()
        if len(item) >= 3 and item[2] is not None:
            third = str(item[2]).strip()
            if kind == "trial":
                trial_id = third
            else:
                cell_id = third
    elif item is not None:
        mouse_id = str(item).strip()

    parts = [f"Mouse: {mouse_id or 'Unknown'}"]
    if kind == "trial":
        if trial_id:
            parts.append(f"Trial: {trial_id}")
        if cell_id:
            parts.append(f"Cell: {cell_id}")
    elif kind != "mouse":
        if cell_id:
            parts.append(f"Cell: {cell_id}")
        elif trial_id:
            parts.append(f"Trial: {trial_id}")
    if date:
        parts.append(f"Date: {date}")
    if session_id and session_id not in {trial_id, cell_id}:
        parts.append(f"Session: {session_id}")
    header = " | ".join(parts)
    if extra:
        return f"{header}\n{extra}"
    return header


def tag_unit_line(line, label, *, individual=True, default_visible=True, point_labels=None):
    """Attach unit hover metadata to a Line2D artist without affecting HDF5 or legends."""
    line._hover_label = str(label)
    line._hover_point_labels = [str(p) for p in point_labels] if point_labels is not None else None
    line._individual_trace = bool(individual)
    line._default_visible = bool(default_visible)
    line.set_visible(bool(default_visible))
    if individual:
        line.set_label("_nolegend_")
    return line


def tag_unit_scatter(collection, labels, *, individual=True, default_visible=True):
    """Attach per-point unit hover metadata to a PathCollection scatter artist."""
    collection._hover_labels = [str(lbl) for lbl in labels]
    collection._individual_trace = bool(individual)
    collection._default_visible = bool(default_visible)
    collection.set_visible(bool(default_visible))
    return collection


def tag_unit_bars(bars, labels, *, individual=False, default_visible=True):
    """Attach unit hover metadata to bar patches (BarContainer or sequence of Patches)."""
    patches = getattr(bars, "patches", None)
    if patches is None:
        patches = [bars] if not isinstance(bars, (list, tuple)) else list(bars)
    if isinstance(labels, str):
        labels = [labels] * len(patches)
    for patch, lbl in zip(patches, labels):
        patch._hover_label = str(lbl)
        patch._individual_trace = bool(individual)
        patch._default_visible = bool(default_visible)
        patch.set_visible(bool(default_visible))
    return bars


def tag_unit_heatmap(image, row_labels, time_s, matrix, *, value_unit="", period_label=""):
    """Attach per-row unit hover metadata to a unit-by-time AxesImage heatmap."""
    image._hover_heatmap = dict(
        row_labels=[str(lbl) for lbl in row_labels],
        time_s=np.asarray(time_s, dtype=float),
        matrix=np.asarray(matrix, dtype=float),
        value_unit=str(value_unit or ""),
        period_label=str(period_label or ""),
    )
    return image


def individual_trace_artists(fig):
    """Return all Matplotlib artists on `fig` tagged as individual unit traces/points."""
    if fig is None:
        return []
    artists = []
    for ax in fig.axes:
        for group in (ax.lines, ax.collections, ax.patches):
            for artist in group:
                if getattr(artist, "_individual_trace", False):
                    artists.append(artist)
    return artists


def has_individual_traces(fig):
    return bool(individual_trace_artists(fig))


def default_individual_traces_visible(fig):
    artists = individual_trace_artists(fig)
    if not artists:
        return True
    return any(getattr(artist, "_default_visible", True) for artist in artists)


def set_individual_traces_visible(fig, visible):
    """Show or hide all tagged individual unit artists on `fig`."""
    visible = bool(visible)
    for artist in individual_trace_artists(fig):
        artist.set_visible(visible)
    controller = getattr(fig, "_hover_controller", None)
    if controller is not None and not visible:
        controller.clear_if_individual()


def _point_to_segments_distance(px, py, pts):
    """Minimum pixel distance from (px, py) to polyline `pts` (N x 2), and nearest vertex index."""
    if len(pts) == 0:
        return np.inf, 0
    v_dists = np.hypot(pts[:, 0] - px, pts[:, 1] - py)
    nearest_vertex = int(np.argmin(v_dists))
    min_dist = float(v_dists[nearest_vertex])
    if len(pts) < 2:
        return min_dist, nearest_vertex
    a = pts[:-1]
    b = pts[1:]
    ab = b - a
    ap = np.column_stack([px - a[:, 0], py - a[:, 1]])
    denom = ab[:, 0] ** 2 + ab[:, 1] ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(denom > 1e-12, (ap[:, 0] * ab[:, 0] + ap[:, 1] * ab[:, 1]) / denom, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj_x = a[:, 0] + t * ab[:, 0]
    proj_y = a[:, 1] + t * ab[:, 1]
    seg_dists = np.hypot(px - proj_x, py - proj_y)
    min_seg = float(np.min(seg_dists))
    return min(min_dist, min_seg), nearest_vertex


class FigureHoverController:
    """Manage interactive unit hover highlighting, floating tooltips, and click-to-pin in FigurePopup."""

    TOLERANCE_PX = 9.0

    def __init__(self, figure, canvas, is_blocked=None):
        self.figure = figure
        self.canvas = canvas
        self.is_blocked = is_blocked or (lambda: False)
        self._annotation = None
        self._annotation_ax = None
        self._active_target = None
        self._saved_style = None
        self._pinned = False
        figure._hover_controller = self

    def _resolve_axes_and_data(self, event):
        if self.figure is None or event is None or getattr(event, "x", None) is None or getattr(event, "y", None) is None:
            return None, None, None
        ax = getattr(event, "inaxes", None)
        if ax is None or ax not in self.figure.axes:
            for candidate in reversed(self.figure.axes):
                if not hasattr(candidate, "_colorbar") and candidate.bbox.contains(event.x, event.y):
                    ax = candidate
                    break
        if ax is None or hasattr(ax, "_colorbar"):
            return None, None, None
        xdata, ydata = getattr(event, "xdata", None), getattr(event, "ydata", None)
        if xdata is None or ydata is None:
            try:
                xdata, ydata = ax.transData.inverted().transform((event.x, event.y))
            except Exception:
                return None, None, None
        return ax, float(xdata), float(ydata)

    def find_target(self, event):
        """Return the closest interactive unit target under `event`, or None."""
        ax, xdata, ydata = self._resolve_axes_and_data(event)
        if ax is None:
            return None
        px, py = float(event.x), float(event.y)
        best = None  # (priority_dist, kind, artist, sub_index, anchor_x, anchor_y, text, ax)

        # 1. Scatter collections
        for collection in ax.collections:
            labels = getattr(collection, "_hover_labels", None)
            if not labels or not collection.get_visible():
                continue
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if offsets.ndim != 2 or len(offsets) == 0:
                continue
            valid = np.isfinite(offsets).all(axis=1)
            if not valid.any():
                continue
            valid_indices = np.flatnonzero(valid)
            disp = ax.transData.transform(offsets[valid])
            dists = np.hypot(disp[:, 0] - px, disp[:, 1] - py)
            local_min = int(np.argmin(dists))
            dist = float(dists[local_min])
            if dist <= self.TOLERANCE_PX:
                idx = int(valid_indices[local_min])
                if idx < len(labels):
                    ax_x, ax_y = float(offsets[idx, 0]), float(offsets[idx, 1])
                    lbl = labels[idx]
                    if "\n" not in lbl:
                        lbl = f"{lbl}\nValue: {ax_y:.4g}"
                    cand = (dist, "scatter", collection, idx, ax_x, ax_y, lbl, ax)
                    if best is None or cand[0] < best[0]:
                        best = cand

        # 2. Bar / Rectangle patches
        for patch in ax.patches:
            lbl = getattr(patch, "_hover_label", None)
            if not lbl or not patch.get_visible():
                continue
            try:
                x0, y0 = float(patch.get_x()), float(patch.get_y())
                w, h = float(patch.get_width()), float(patch.get_height())
            except Exception:
                continue
            xmin, xmax = min(x0, x0 + w), max(x0, x0 + w)
            ymin, ymax = min(y0, y0 + h), max(y0, y0 + h)
            if xmin <= xdata <= xmax and ymin <= ydata <= ymax:
                cand = (0.5, "patch", patch, 0, x0 + w * 0.5, y0 + h * 0.5, lbl, ax)
                if best is None or cand[0] < best[0]:
                    best = cand

        # 3. Line2D traces
        for line in ax.lines:
            lbl = getattr(line, "_hover_label", None)
            if not lbl or not line.get_visible():
                continue
            xs = np.asarray(line.get_xdata(), dtype=float)
            ys = np.asarray(line.get_ydata(), dtype=float)
            valid = np.isfinite(xs) & np.isfinite(ys)
            if not valid.any():
                continue
            valid_indices = np.flatnonzero(valid)
            pts = ax.transData.transform(np.column_stack([xs[valid], ys[valid]]))
            dist, local_vertex = _point_to_segments_distance(px, py, pts)
            if dist <= self.TOLERANCE_PX:
                v_idx = int(valid_indices[local_vertex])
                point_labels = getattr(line, "_hover_point_labels", None)
                text = point_labels[v_idx] if (point_labels and v_idx < len(point_labels)) else lbl
                ax_x, ax_y = float(xs[v_idx]), float(ys[v_idx])
                if "Value:" not in text and "y =" not in text:
                    text = f"{text}\nx = {ax_x:.4g}, y = {ax_y:.4g}"
                cand = (dist + 0.25, "line", line, v_idx, ax_x, ax_y, text, ax)
                if best is None or cand[0] < best[0]:
                    best = cand

        # 4. Unit-by-time heatmaps
        if best is None:
            for image in ax.images:
                info = getattr(image, "_hover_heatmap", None)
                if not info or not image.get_visible():
                    continue
                row_labels = info["row_labels"]
                time_s = info["time_s"]
                matrix = info["matrix"]
                row_idx = int(np.floor(ydata))
                if 0 <= row_idx < len(row_labels) and len(time_s) and time_s[0] <= xdata <= time_s[-1]:
                    t_idx = int(np.argmin(np.abs(time_s - xdata)))
                    val = matrix[row_idx, t_idx] if matrix.ndim == 2 and t_idx < matrix.shape[1] else np.nan
                    val_str = f"{val:.4g} {info['value_unit']}".strip() if np.isfinite(val) else "NaN"
                    text = f"{row_labels[row_idx]}\nt = {time_s[t_idx]:.3g} s | {val_str}"
                    cand = (self.TOLERANCE_PX, "heatmap", image, row_idx, float(time_s[t_idx]), row_idx + 0.5, text, ax)
                    best = cand
                    break

        if best is None:
            return None
        _, kind, artist, sub_index, ax_x, ax_y, text, target_ax = best
        return dict(
            key=(kind, id(artist), sub_index if kind in {"scatter", "heatmap"} else 0),
            kind=kind,
            artist=artist,
            sub_index=sub_index,
            x=ax_x,
            y=ax_y,
            text=text,
            ax=target_ax,
        )

    def _restore_artist_style(self):
        if self._saved_style is None:
            return
        kind = self._saved_style["kind"]
        artist = self._saved_style["artist"]
        try:
            if kind == "line":
                artist.set_linewidth(self._saved_style["linewidth"])
                artist.set_alpha(self._saved_style["alpha"])
                artist.set_zorder(self._saved_style["zorder"])
            elif kind == "patch":
                artist.set_alpha(self._saved_style["alpha"])
                artist.set_edgecolor(self._saved_style["edgecolor"])
                artist.set_linewidth(self._saved_style["linewidth"])
                artist.set_zorder(self._saved_style["zorder"])
        except Exception:
            pass
        self._saved_style = None

    def _apply_artist_highlight(self, target):
        self._restore_artist_style()
        kind = target["kind"]
        artist = target["artist"]
        if kind == "line":
            orig_lw = float(artist.get_linewidth() or 1.0)
            orig_alpha = artist.get_alpha()
            orig_zorder = float(artist.get_zorder() or 2.0)
            self._saved_style = dict(kind="line", artist=artist, linewidth=orig_lw, alpha=orig_alpha, zorder=orig_zorder)
            artist.set_linewidth(max(orig_lw * 2.25, 2.0))
            artist.set_alpha(1.0)
            artist.set_zorder(max(orig_zorder, 9.0))
        elif kind == "patch":
            self._saved_style = dict(
                kind="patch",
                artist=artist,
                alpha=artist.get_alpha(),
                edgecolor=artist.get_edgecolor(),
                linewidth=artist.get_linewidth(),
                zorder=artist.get_zorder(),
            )
            artist.set_alpha(1.0)
            artist.set_edgecolor("#111111")
            artist.set_linewidth(1.6)
            artist.set_zorder(max(float(artist.get_zorder() or 2.0), 9.0))

    def _remove_annotation(self):
        if self._annotation is not None:
            try:
                self._annotation.remove()
            except Exception:
                pass
        self._annotation = None
        self._annotation_ax = None

    def _show_annotation(self, target):
        self._remove_annotation()
        ax = target["ax"]
        x, y = target["x"], target["y"]
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        x_mid = 0.5 * (xlim[0] + xlim[1])
        y_mid = 0.5 * (ylim[0] + ylim[1])
        dx = -12 if (xlim[1] >= xlim[0] and x > x_mid) or (xlim[1] < xlim[0] and x < x_mid) else 12
        dy = -12 if (ylim[1] >= ylim[0] and y > y_mid) or (ylim[1] < ylim[0] and y < y_mid) else 12
        ha = "right" if dx < 0 else "left"
        va = "top" if dy < 0 else "bottom"
        label_text = target["text"] + ("\n[Pinned — click to unpin]" if self._pinned else "")
        annot = ax.annotate(
            label_text,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va=va,
            fontsize=8.5,
            fontfamily="Arial",
            color="#111111",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#fff6d6" if self._pinned else "#fffff8",
                edgecolor="#1766a1" if self._pinned else "#444444",
                alpha=0.95,
                linewidth=1.25 if self._pinned else 0.9,
            ),
            arrowprops=dict(arrowstyle="->", color="#1766a1" if self._pinned else "#555555", lw=0.9),
            zorder=25,
        )
        annot.set_in_layout(False)
        self._annotation = annot
        self._annotation_ax = ax

    def _activate(self, target, pinned=False):
        self._pinned = bool(pinned)
        self._active_target = target
        self._apply_artist_highlight(target)
        self._show_annotation(target)
        if self.canvas is not None:
            self.canvas.draw_idle()

    def clear(self, redraw=True):
        changed = self._active_target is not None or self._annotation is not None or self._saved_style is not None
        self._pinned = False
        self._active_target = None
        self._restore_artist_style()
        self._remove_annotation()
        if changed and redraw and self.canvas is not None:
            self.canvas.draw_idle()

    def clear_if_individual(self):
        if self._active_target is not None and getattr(self._active_target["artist"], "_individual_trace", False):
            self.clear(redraw=True)

    def on_motion(self, event):
        if self.is_blocked():
            return
        if self._pinned:
            return
        target = self.find_target(event)
        if target is None:
            if self._active_target is not None:
                self.clear(redraw=True)
            return
        if (
            self._active_target is not None
            and self._active_target["key"] == target["key"]
            and self._active_target["text"] == target["text"]
        ):
            return
        self._activate(target, pinned=False)

    def on_press(self, event):
        if self.is_blocked() or getattr(event, "button", None) != 1:
            return
        target = self.find_target(event)
        if target is None:
            if self._pinned or self._active_target is not None:
                self.clear(redraw=True)
            return
        if self._pinned and self._active_target is not None and self._active_target["key"] == target["key"]:
            # Toggle pin off into normal hover state
            self._activate(target, pinned=False)
        else:
            self._activate(target, pinned=True)

    def on_leave(self, _event=None):
        if not self._pinned and self._active_target is not None:
            self.clear(redraw=True)

    @contextmanager
    def suspended(self):
        """Temporarily remove hover/pinned overlays and highlights during figure export."""
        saved_target = self._active_target
        saved_pinned = self._pinned
        if saved_target is not None or self._annotation is not None or self._saved_style is not None:
            self._restore_artist_style()
            self._remove_annotation()
        try:
            yield
        finally:
            if saved_target is not None and self.figure is not None:
                self._pinned = saved_pinned
                self._active_target = saved_target
                self._apply_artist_highlight(saved_target)
                self._show_annotation(saved_target)

    def dispose(self):
        self.clear(redraw=False)
        if self.figure is not None and getattr(self.figure, "_hover_controller", None) is self:
            self.figure._hover_controller = None
        self.figure = None
        self.canvas = None


@contextmanager
def suspend_interactive_state(fig):
    """Ensure any active hover/pinned callouts or highlights on `fig` are hidden during export."""
    controller = getattr(fig, "_hover_controller", None)
    if controller is None:
        yield
    else:
        with controller.suspended():
            yield

"""Serializable figure geometry shared by popup previews and batch exports."""
from pathlib import Path
import json
import hashlib

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.container import BarContainer, ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.text import Text

from .analysis_helpers import _wrap_figure_titles
from .infusion_figure_interactive import suspend_interactive_state


GLOBAL_STYLE_KEY = "__default_style__"
STYLE_KEYS = (
    "title_fontsize",
    "label_fontsize",
    "tick_fontsize",
    "legend_fontsize",
    "main_linewidth",
    "individual_linewidth",
    "reference_linewidth",
    "marker_size",
)
STYLE_LIMITS = {
    "title_fontsize": (4.0, 48.0),
    "label_fontsize": (4.0, 48.0),
    "tick_fontsize": (4.0, 48.0),
    "legend_fontsize": (4.0, 48.0),
    "main_linewidth": (0.1, 12.0),
    "individual_linewidth": (0.1, 12.0),
    "reference_linewidth": (0.1, 12.0),
    "marker_size": (0.5, 30.0),
}
DEFAULT_STYLE_FALLBACKS = {
    "title_fontsize": 11.0,
    "label_fontsize": 10.0,
    "tick_fontsize": 9.0,
    "legend_fontsize": 8.5,
    "main_linewidth": 1.5,
    "individual_linewidth": 0.8,
    "reference_linewidth": 0.8,
    "marker_size": 5.0,
}


def layout_signature(fig):
    return dict(axes=["colorbar" if hasattr(ax, "_colorbar") else f"panel:{ax.get_xscale()}:{ax.get_yscale()}" for ax in fig.axes],
                texts=len(fig.texts), legends=sum(ax.get_legend() is not None for ax in fig.axes)+len(fig.legends))


def layout_key(fig, family):
    identity = json.dumps([family, layout_signature(fig)], sort_keys=True, separators=(",", ":"))
    return "figure_"+hashlib.sha256(identity.encode()).hexdigest()


def figure_legends(fig):
    return [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]+list(fig.legends)


def _axis_mappable(ax):
    if hasattr(ax, "_colorbar") and getattr(ax._colorbar, "mappable", None) is not None:
        return ax._colorbar.mappable
    if getattr(ax, "images", None):
        return ax.images[0]
    from matplotlib.collections import QuadMesh
    for artist in getattr(ax, "collections", ()):
        if isinstance(artist, QuadMesh):
            return artist
    return None


def capture_scales(fig):
    scales = []
    for ax in fig.axes:
        xlim = [float(v) for v in ax.get_xlim()]
        ylim = [float(v) for v in ax.get_ylim()]
        mappable = _axis_mappable(ax)
        clim = None
        if mappable is not None:
            lo, hi = mappable.get_clim()
            if np.isfinite([lo, hi]).all():
                clim = [float(lo), float(hi)]
        scales.append(dict(xlim=xlim, ylim=ylim, clim=clim))
    return scales


def apply_scales(fig, scales):
    if not isinstance(scales, list) or len(scales) != len(fig.axes):
        return False
    seen_mappables = set()
    for ax, entry in zip(fig.axes, scales):
        if not isinstance(entry, dict):
            continue
        is_cbar = hasattr(ax, "_colorbar")
        if not is_cbar:
            xlim = entry.get("xlim")
            if (isinstance(xlim, (list, tuple)) and len(xlim) == 2
                    and np.isfinite(xlim).all() and float(xlim[0]) != float(xlim[1])):
                ax.set_xlim(float(xlim[0]), float(xlim[1]))
            ylim = entry.get("ylim")
            if (isinstance(ylim, (list, tuple)) and len(ylim) == 2
                    and np.isfinite(ylim).all() and float(ylim[0]) != float(ylim[1])):
                ax.set_ylim(float(ylim[0]), float(ylim[1]))
        clim = entry.get("clim")
        mappable = _axis_mappable(ax)
        if (not is_cbar and mappable is not None and id(mappable) not in seen_mappables
                and isinstance(clim, (list, tuple)) and len(clim) == 2
                and np.isfinite(clim).all() and float(clim[0]) < float(clim[1])):
            seen_mappables.add(id(mappable))
            mappable.set_clim(float(clim[0]), float(clim[1]))
            if getattr(mappable, "colorbar", None) is not None:
                mappable.colorbar.update_normal(mappable)
    return True


def set_default_figure_font(fig):
    """Use one desktop font for generic labels; keep explicitly chosen fonts."""
    for text in fig.findobj(match=Text):
        if text.get_fontfamily() == ["sans-serif"]:
            text.set_fontfamily("Arial")


def capture_layout(fig, dpi=300):
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    inverse = fig.transFigure.inverted()
    return dict(signature=layout_signature(fig), width=float(fig.get_figwidth()),
                height=float(fig.get_figheight()), dpi=int(dpi),
                axes=[list(ax.get_position().bounds) for ax in fig.axes],
                texts=[list(text.get_position()) for text in fig.texts],
                legends=[list(inverse.transform((legend.get_window_extent().x0,
                                                  legend.get_window_extent().y1)))
                         for legend in figure_legends(fig)])


def valid_style(style):
    if not isinstance(style, dict):
        return False
    for key, value in style.items():
        if key not in STYLE_LIMITS or isinstance(value, bool):
            return False
        try:
            val = float(value)
        except (TypeError, ValueError):
            return False
        lo, hi = STYLE_LIMITS[key]
        if not np.isfinite(val) or not (lo <= val <= hi):
            return False
    return True


def merge_styles(base_style, override_style):
    merged = {}
    if valid_style(base_style):
        merged.update({k: float(v) for k, v in base_style.items()})
    if valid_style(override_style):
        merged.update({k: float(v) for k, v in override_style.items()})
    return merged


def _is_reference_line(ax, line):
    tx = line.get_transform()
    return tx == ax.get_xaxis_transform() or tx == ax.get_yaxis_transform()


def _errorbar_members(ax):
    cap_line_ids = set()
    error_col_ids = set()
    for container in getattr(ax, "containers", ()):
        if isinstance(container, ErrorbarContainer):
            _, caplines, barlinecols = container
            for cap in (caplines or ()):
                cap_line_ids.add(id(cap))
            for col in (barlinecols or ()):
                error_col_ids.add(id(col))
    return cap_line_ids, error_col_ids


def _bar_patches(ax):
    patches = []
    for container in getattr(ax, "containers", ()):
        if isinstance(container, BarContainer):
            patches.extend(container.patches)
    return patches


def _has_visible_marker(line):
    marker = line.get_marker()
    return marker not in (None, "", "None", "none", "_", "|")


def _has_visible_line(line):
    ls = line.get_linestyle()
    return ls not in (None, "", "None", "none")


def _axis_title_texts(ax):
    return [t for t in (ax.title, getattr(ax, "_left_title", None), getattr(ax, "_right_title", None)) if t is not None]


def _axis_tick_labels(ax):
    return (
        list(ax.xaxis.get_ticklabels(which="both"))
        + list(ax.yaxis.get_ticklabels(which="both"))
        + [ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
    )


def _axis_ticks(ax):
    return (
        list(ax.xaxis.get_major_ticks())
        + list(ax.xaxis.get_minor_ticks())
        + list(ax.yaxis.get_major_ticks())
        + list(ax.yaxis.get_minor_ticks())
    )


def _legend_handles(legend):
    handles = getattr(legend, "legend_handles", None)
    if handles is None:
        handles = getattr(legend, "legendHandles", ())
    return handles or ()


def _legend_symbol_artists(legend):
    lines = list(legend.findobj(match=Line2D))
    scatters = [c for c in legend.findobj(match=PathCollection) if isinstance(c, PathCollection)]
    line_cols = [c for c in legend.findobj(match=LineCollection) if isinstance(c, LineCollection)]
    return lines, scatters, line_cols


def _legend_line_roles(fig):
    roles = {}
    for ax in fig.axes:
        if hasattr(ax, "_colorbar"):
            continue
        for line in ax.lines:
            label = str(line.get_label() or "")
            if not label or label.startswith("_"):
                continue
            if _is_reference_line(ax, line):
                roles[label] = "reference"
            elif getattr(line, "_individual_trace", False):
                roles[label] = "individual"
            else:
                roles[label] = "main"
    return roles


def snapshot_artist_styles(fig):
    """Record exact original per-artist font sizes, line widths, and marker sizes."""
    with suspend_interactive_state(fig):
        texts = []
        seen_texts = set()

        def _add_text(txt):
            if txt is not None and id(txt) not in seen_texts:
                seen_texts.add(id(txt))
                texts.append((txt, float(txt.get_fontsize())))

        for txt in fig.texts:
            _add_text(txt)
        axes_tick_params = []
        spines = []
        gridlines = []
        lines = []
        seen_lines = set()
        line_cols = []
        seen_line_cols = set()
        bar_patches = []
        scatters = []
        seen_scatters = set()

        for ax in fig.axes:
            for txt in _axis_title_texts(ax):
                _add_text(txt)
            _add_text(ax.xaxis.label)
            _add_text(ax.yaxis.label)
            for txt in ax.texts:
                _add_text(txt)
            for txt in _axis_tick_labels(ax):
                _add_text(txt)

            tick_entries = []
            for tick in _axis_ticks(ax):
                tick_entries.append((
                    tick,
                    float(tick.tick1line.get_linewidth()),
                    float(tick.tick2line.get_linewidth()),
                ))
            axes_tick_params.append((
                ax,
                dict(getattr(ax.xaxis, "_major_tick_kw", {})),
                dict(getattr(ax.xaxis, "_minor_tick_kw", {})),
                dict(getattr(ax.yaxis, "_major_tick_kw", {})),
                dict(getattr(ax.yaxis, "_minor_tick_kw", {})),
                tick_entries,
            ))

            for spine in ax.spines.values():
                spines.append((spine, float(spine.get_linewidth())))
            for gl in list(ax.xaxis.get_gridlines()) + list(ax.yaxis.get_gridlines()):
                gridlines.append((gl, float(gl.get_linewidth())))

            if not hasattr(ax, "_colorbar"):
                for line in ax.lines:
                    if id(line) not in seen_lines:
                        seen_lines.add(id(line))
                        lines.append((
                            line,
                            float(line.get_linewidth()),
                            float(line.get_markersize()),
                            float(line.get_markeredgewidth()),
                        ))
                _, error_col_ids = _errorbar_members(ax)
                for col in ax.collections:
                    if id(col) in error_col_ids and isinstance(col, LineCollection):
                        if id(col) not in seen_line_cols:
                            seen_line_cols.add(id(col))
                            line_cols.append((col, [float(w) for w in col.get_linewidths()]))
                    elif isinstance(col, PathCollection) and id(col) not in seen_scatters:
                        seen_scatters.add(id(col))
                        scatters.append((col, np.array(col.get_sizes(), dtype=float, copy=True)))
                for patch in _bar_patches(ax):
                    bar_patches.append((patch, float(patch.get_linewidth())))

        for legend in figure_legends(fig):
            for txt in legend.get_texts():
                _add_text(txt)
            _add_text(legend.get_title())
            leg_lines, leg_scatters, leg_cols = _legend_symbol_artists(legend)
            for line in leg_lines:
                if id(line) not in seen_lines:
                    seen_lines.add(id(line))
                    lines.append((
                        line,
                        float(line.get_linewidth()),
                        float(line.get_markersize()),
                        float(line.get_markeredgewidth()),
                    ))
            for col in leg_cols:
                if id(col) not in seen_line_cols:
                    seen_line_cols.add(id(col))
                    line_cols.append((col, [float(w) for w in col.get_linewidths()]))
            for col in leg_scatters:
                if id(col) not in seen_scatters:
                    seen_scatters.add(id(col))
                    scatters.append((col, np.array(col.get_sizes(), dtype=float, copy=True)))

        return dict(
            texts=texts,
            axes_tick_params=axes_tick_params,
            spines=spines,
            gridlines=gridlines,
            lines=lines,
            line_cols=line_cols,
            bar_patches=bar_patches,
            scatters=scatters,
        )


def restore_default_style(fig):
    """Restore exact per-artist native styles captured during prepare_figure."""
    snap = getattr(fig, "_default_artist_styles", None)
    if not snap:
        return False
    with suspend_interactive_state(fig):
        for ax, xmaj, xmin, ymaj, ymin, tick_entries in snap.get("axes_tick_params", ()):
            for axis_obj, maj_kw, min_kw in ((ax.xaxis, xmaj, xmin), (ax.yaxis, ymaj, ymin)):
                for kw_attr, orig_kw in (("_major_tick_kw", maj_kw), ("_minor_tick_kw", min_kw)):
                    target_kw = getattr(axis_obj, kw_attr, None)
                    if isinstance(target_kw, dict):
                        target_kw.clear()
                        target_kw.update(orig_kw)
            for tick, w1, w2 in tick_entries:
                tick.tick1line.set_linewidth(w1)
                tick.tick2line.set_linewidth(w2)
        for txt, fs in snap.get("texts", ()):
            txt.set_fontsize(fs)
        for spine, lw in snap.get("spines", ()):
            spine.set_linewidth(lw)
        for gl, lw in snap.get("gridlines", ()):
            gl.set_linewidth(lw)
        for line, lw, ms, mew in snap.get("lines", ()):
            line.set_linewidth(lw)
            line.set_markersize(ms)
            line.set_markeredgewidth(mew)
        for col, lws in snap.get("line_cols", ()):
            col.set_linewidths(lws)
        for patch, lw in snap.get("bar_patches", ()):
            patch.set_linewidth(lw)
        for col, sizes in snap.get("scatters", ()):
            col.set_sizes(sizes)
        fig._applied_style = {}
    return True


def capture_style(fig):
    """Measure representative font, line, and marker sizes (pt) across fig artists."""
    with suspend_interactive_state(fig):
        buckets = {k: [] for k in STYLE_KEYS}
        for txt in fig.texts:
            if txt.get_text().strip():
                buckets["title_fontsize"].append(float(txt.get_fontsize()))
        for ax in fig.axes:
            for txt in _axis_title_texts(ax):
                if txt.get_text().strip():
                    buckets["title_fontsize"].append(float(txt.get_fontsize()))
            for txt in (ax.xaxis.label, ax.yaxis.label, *ax.texts):
                if txt.get_text().strip():
                    buckets["label_fontsize"].append(float(txt.get_fontsize()))
            for txt in list(ax.xaxis.get_ticklabels()) + list(ax.yaxis.get_ticklabels()):
                buckets["tick_fontsize"].append(float(txt.get_fontsize()))
            if not hasattr(ax, "_colorbar"):
                cap_line_ids, error_col_ids = _errorbar_members(ax)
                for line in ax.lines:
                    if id(line) in cap_line_ids:
                        continue
                    is_ref = _is_reference_line(ax, line)
                    if is_ref:
                        buckets["reference_linewidth"].append(float(line.get_linewidth()))
                    else:
                        if _has_visible_line(line) and line.get_visible():
                            key = "individual_linewidth" if getattr(line, "_individual_trace", False) else "main_linewidth"
                            buckets[key].append(float(line.get_linewidth()))
                        if _has_visible_marker(line):
                            buckets["marker_size"].append(float(line.get_markersize()))
                for col in ax.collections:
                    if id(col) in error_col_ids and isinstance(col, LineCollection):
                        for lw in col.get_linewidths():
                            if np.isfinite(lw) and lw > 0:
                                buckets["main_linewidth"].append(float(lw))
                    elif isinstance(col, PathCollection):
                        for s in np.asarray(col.get_sizes(), dtype=float):
                            if np.isfinite(s) and s > 0:
                                buckets["marker_size"].append(float(np.sqrt(s)))
                for patch in _bar_patches(ax):
                    lw = float(patch.get_linewidth())
                    if np.isfinite(lw) and lw > 0:
                        buckets["main_linewidth"].append(lw)
        if not buckets["reference_linewidth"]:
            for ax in fig.axes:
                for spine in ax.spines.values():
                    if spine.get_visible():
                        buckets["reference_linewidth"].append(float(spine.get_linewidth()))
        for legend in figure_legends(fig):
            for txt in legend.get_texts():
                buckets["legend_fontsize"].append(float(txt.get_fontsize()))

        result = {}
        for key in STYLE_KEYS:
            vals = [v for v in buckets[key] if np.isfinite(v)]
            result[key] = round(float(np.median(vals)), 2) if vals else DEFAULT_STYLE_FALLBACKS[key]
        return result


def apply_style(fig, style):
    """Apply validated font, line, and marker size overrides across all matching artists."""
    if not valid_style(style):
        return False
    if not style:
        return True
    with suspend_interactive_state(fig):
        clean = {k: float(v) for k, v in style.items()}
        if "title_fontsize" in clean:
            fs = clean["title_fontsize"]
            for txt in fig.texts:
                txt.set_fontsize(fs)
            for ax in fig.axes:
                for txt in _axis_title_texts(ax):
                    txt.set_fontsize(fs)
        if "label_fontsize" in clean:
            fs = clean["label_fontsize"]
            for ax in fig.axes:
                ax.xaxis.label.set_fontsize(fs)
                ax.yaxis.label.set_fontsize(fs)
                for txt in ax.texts:
                    txt.set_fontsize(fs)
        if "tick_fontsize" in clean:
            fs = clean["tick_fontsize"]
            for ax in fig.axes:
                ax.tick_params(axis="both", which="both", labelsize=fs)
                for txt in _axis_tick_labels(ax):
                    txt.set_fontsize(fs)
        if "legend_fontsize" in clean:
            fs = clean["legend_fontsize"]
            for legend in figure_legends(fig):
                for txt in legend.get_texts():
                    txt.set_fontsize(fs)
                legend.get_title().set_fontsize(fs)

        line_roles = _legend_line_roles(fig)
        if "main_linewidth" in clean:
            lw = clean["main_linewidth"]
            for ax in fig.axes:
                if hasattr(ax, "_colorbar"):
                    continue
                cap_line_ids, error_col_ids = _errorbar_members(ax)
                for line in ax.lines:
                    if id(line) in cap_line_ids:
                        line.set_linewidth(lw)
                        line.set_markeredgewidth(lw)
                    elif not _is_reference_line(ax, line) and not getattr(line, "_individual_trace", False):
                        if _has_visible_line(line):
                            line.set_linewidth(lw)
                for col in ax.collections:
                    if id(col) in error_col_ids and isinstance(col, LineCollection):
                        col.set_linewidths([lw])
                for patch in _bar_patches(ax):
                    if float(patch.get_linewidth()) > 0:
                        patch.set_linewidth(lw)
            for legend in figure_legends(fig):
                leg_lines, _, leg_cols = _legend_symbol_artists(legend)
                for line in leg_lines:
                    role = line_roles.get(str(line.get_label() or ""), "main")
                    if line.get_marker() in ("_", "|"):
                        line.set_linewidth(lw)
                        line.set_markeredgewidth(lw)
                    elif role == "main" and _has_visible_line(line):
                        line.set_linewidth(lw)
                for col in leg_cols:
                    col.set_linewidths([lw])

        if "individual_linewidth" in clean:
            lw = clean["individual_linewidth"]
            for ax in fig.axes:
                if hasattr(ax, "_colorbar"):
                    continue
                cap_line_ids, _ = _errorbar_members(ax)
                for line in ax.lines:
                    if id(line) in cap_line_ids or _is_reference_line(ax, line):
                        continue
                    if getattr(line, "_individual_trace", False) and _has_visible_line(line):
                        line.set_linewidth(lw)
            for legend in figure_legends(fig):
                leg_lines, _, _ = _legend_symbol_artists(legend)
                for line in leg_lines:
                    if line_roles.get(str(line.get_label() or "")) == "individual" and _has_visible_line(line):
                        line.set_linewidth(lw)

        if "reference_linewidth" in clean:
            lw = clean["reference_linewidth"]
            for ax in fig.axes:
                for line in ax.lines:
                    if _is_reference_line(ax, line):
                        line.set_linewidth(lw)
                for spine in ax.spines.values():
                    spine.set_linewidth(lw)
                ax.tick_params(axis="both", which="both", width=lw)
                for gl in list(ax.xaxis.get_gridlines()) + list(ax.yaxis.get_gridlines()):
                    gl.set_linewidth(lw)
            for legend in figure_legends(fig):
                leg_lines, _, _ = _legend_symbol_artists(legend)
                for line in leg_lines:
                    if line_roles.get(str(line.get_label() or "")) == "reference" and _has_visible_line(line):
                        line.set_linewidth(lw)

        if "marker_size" in clean:
            ms = clean["marker_size"]
            for ax in fig.axes:
                if hasattr(ax, "_colorbar"):
                    continue
                cap_line_ids, _ = _errorbar_members(ax)
                for line in ax.lines:
                    if id(line) in cap_line_ids or _is_reference_line(ax, line):
                        continue
                    if _has_visible_marker(line):
                        line.set_markersize(ms)
                for col in ax.collections:
                    if isinstance(col, PathCollection):
                        col.set_sizes([ms ** 2])
            for legend in figure_legends(fig):
                leg_lines, leg_scatters, _ = _legend_symbol_artists(legend)
                for line in leg_lines:
                    if _has_visible_marker(line):
                        line.set_markersize(ms)
                for col in leg_scatters:
                    col.set_sizes([ms ** 2])

        fig._applied_style = {**getattr(fig, "_applied_style", {}), **clean}
    return True


def valid_layout(fig, config):
    try:
        if not isinstance(config, dict) or config.get("signature") != layout_signature(fig):
            return False
        if not all(np.isfinite(config[k]) and 1 <= config[k] <= 40 for k in ("width", "height")):
            return False
        if not 72 <= config["dpi"] <= 1200:
            return False
        if len(config["axes"]) != len(fig.axes) or len(config["texts"]) != len(fig.texts):
            return False
        if len(config["legends"]) != len(figure_legends(fig)):
            return False
        for rect in config["axes"]:
            x, y, w, h = rect
            if not np.isfinite(rect).all() or min(x, y) < 0 or min(w, h) <= 0 or x+w > 1.00001 or y+h > 1.00001:
                return False
        for point in config["texts"]+config["legends"]:
            if len(point) != 2 or not np.isfinite(point).all() or min(point) < 0 or max(point) > 1:
                return False
        if "scales" in config and config["scales"] is not None:
            if not isinstance(config["scales"], list) or len(config["scales"]) != len(fig.axes):
                return False
            for entry in config["scales"]:
                if not isinstance(entry, dict):
                    return False
                for key in ("xlim", "ylim"):
                    vals = entry.get(key)
                    if vals is not None:
                        if len(vals) != 2 or not np.isfinite(vals).all() or float(vals[0]) == float(vals[1]):
                            return False
                cvals = entry.get("clim")
                if cvals is not None:
                    if len(cvals) != 2 or not np.isfinite(cvals).all() or float(cvals[0]) >= float(cvals[1]):
                        return False
        if "style" in config and config["style"] is not None:
            if not valid_style(config["style"]):
                return False
        return True
    except (KeyError, TypeError, ValueError):
        return False


def apply_layout(fig, config, *, base_style=None):
    if not valid_layout(fig, config):
        return False
    fig.set_layout_engine(None)
    fig.set_size_inches(config["width"], config["height"], forward=True)
    for ax, rect in zip(fig.axes, config["axes"]):
        ax.set_axes_locator(None)
        if hasattr(ax, "_colorbar"):
            ax.set_box_aspect(None)
            ax.set_aspect("auto")
        ax.set_position(rect)
    for text, position in zip(fig.texts, config["texts"]):
        text.set_position(position)
    for legend, position in zip(figure_legends(fig), config["legends"]):
        legend._loc = 2  # Upper left, in figure coordinates (also supports older Matplotlib).
        legend.borderaxespad = 0
        legend.set_bbox_to_anchor(position, transform=fig.transFigure)
        legend.set_in_layout(False)
    if config.get("scales"):
        apply_scales(fig, config["scales"])
    effective_style = merge_styles(base_style, config.get("style"))
    if effective_style:
        restore_default_style(fig)
        apply_style(fig, effective_style)
    elif getattr(fig, "_applied_style", None):
        restore_default_style(fig)
    fig._export_dpi = config["dpi"]
    return True


def apply_presets(fig, presets):
    """Apply both global default style and per-figure layout/style presets to `fig`."""
    presets = presets or {}
    raw_global = presets.get(GLOBAL_STYLE_KEY)
    global_style = raw_global if valid_style(raw_global) else None
    saved = presets.get(getattr(fig, "_layout_key", None))
    if saved is not None and valid_layout(fig, saved):
        return apply_layout(fig, saved, base_style=global_style)
    if global_style:
        restore_default_style(fig)
        return apply_style(fig, global_style)
    if getattr(fig, "_applied_style", None):
        restore_default_style(fig)
    return False


def prepare_figure(fig, family, presets=None):
    set_default_figure_font(fig)
    _wrap_figure_titles(fig)
    fig._layout_family = family
    fig._layout_key = layout_key(fig, family)
    fig._default_artist_styles = snapshot_artist_styles(fig)
    fig._default_style = capture_style(fig)
    fig._applied_style = {}
    fig._default_layout = capture_layout(fig)
    fig._default_layout["family"] = family
    fig._default_scales = capture_scales(fig)
    apply_layout(fig, fig._default_layout)
    apply_presets(fig, presets)
    return fig


def save_exact_figure(fig, path, dpi=None):
    """Preserve the edited canvas and keep SVG labels as editable text."""
    path = Path(path)
    if path.suffix.lower() not in {".png", ".svg", ".pdf", ".ai"}:
        raise ValueError("Choose PNG, SVG, PDF, or Adobe Illustrator (AI)")
    with suspend_interactive_state(fig):
        if path.suffix.lower() == ".ai":
            from .infusion_illustrator import save_ai_figure
            return save_ai_figure(fig, path, dpi)
        set_default_figure_font(fig)
        # Match Go/NoGo exports: retain each label's font and position as live text
        # for Inkscape, regardless of earlier plotting code's global SVG settings.
        with rc_context({"savefig.bbox": None, "svg.fonttype": "none", "svg.image_inline": True}):
            fig.savefig(str(path), dpi=dpi or getattr(fig, "_export_dpi", 300), bbox_inches=None,
                        facecolor="white", transparent=False)

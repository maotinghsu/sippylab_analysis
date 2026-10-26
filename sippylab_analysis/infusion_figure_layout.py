"""Serializable figure geometry shared by popup previews and batch exports."""
from pathlib import Path
import json
import hashlib

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text

from .analysis_helpers import _wrap_figure_titles


def layout_signature(fig):
    return dict(axes=["colorbar" if hasattr(ax, "_colorbar") else f"panel:{ax.get_xscale()}:{ax.get_yscale()}" for ax in fig.axes],
                texts=len(fig.texts), legends=sum(ax.get_legend() is not None for ax in fig.axes)+len(fig.legends))


def layout_key(fig, family):
    identity = json.dumps([family, layout_signature(fig)], sort_keys=True, separators=(",", ":"))
    return "figure_"+hashlib.sha256(identity.encode()).hexdigest()


def figure_legends(fig):
    return [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]+list(fig.legends)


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
        return True
    except (KeyError, TypeError, ValueError):
        return False


def apply_layout(fig, config):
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
    fig._export_dpi = config["dpi"]
    return True


def prepare_figure(fig, family, presets=None):
    set_default_figure_font(fig)
    _wrap_figure_titles(fig)
    fig._layout_family = family
    fig._layout_key = layout_key(fig, family)
    fig._default_layout = capture_layout(fig)
    fig._default_layout["family"] = family
    apply_layout(fig, fig._default_layout)
    apply_layout(fig, (presets or {}).get(fig._layout_key))
    return fig


def save_exact_figure(fig, path, dpi=None):
    """Preserve the edited canvas and keep SVG labels as editable text."""
    path = Path(path)
    if path.suffix.lower() not in {".png", ".svg", ".pdf", ".ai"}:
        raise ValueError("Choose PNG, SVG, PDF, or Adobe Illustrator (AI)")
    if path.suffix.lower() == ".ai":
        from .infusion_illustrator import save_ai_figure
        return save_ai_figure(fig, path, dpi)
    set_default_figure_font(fig)
    # Match Go/NoGo exports: retain each label's font and position as live text
    # for Inkscape, regardless of earlier plotting code's global SVG settings.
    with rc_context({"savefig.bbox": None, "svg.fonttype": "none", "svg.image_inline": True}):
        fig.savefig(str(path), dpi=dpi or getattr(fig, "_export_dpi", 300), bbox_inches=None,
                    facecolor="white", transparent=False)

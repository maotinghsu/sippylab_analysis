"""Read-only pupil dynamics without pupil event detection or video playback."""
import numpy as np
from matplotlib.figure import Figure
from .infusion_dataset import load_dataset, get_session
from .infusion_trimming import analysis_view
from .infusion_group_traces import check_source
from .video_storage import check_cancel


def load_pupil_dynamics(row, cancel=lambda: False):
    check_source(row)
    check_cancel(cancel)
    session = get_session(load_dataset(row["path"]), row["raw_cell_id"], row["session_id"])
    metrics = analysis_view(session)["video_metrics"]
    times = np.asarray(metrics["ws_time_s"], float)
    events = session["infusions"]["measured_WS"]
    starts, stops = np.asarray(events["onset_s"], float), np.asarray(events["offset_s"], float)
    link = session.get("metadata", {}).get("baseline_reference", {})
    onset = float(starts[0]) if len(starts) else -float(link.get("elapsed_from_infusion_s", 0))
    label = "Seconds from first measured infusion onset" if len(starts) or link else "Seconds from recording start"
    result = dict(source=dict(row), time_s=times-onset, time_label=label,
        infusion_intervals_s=np.column_stack((starts-onset, stops-onset)),
        gaps=np.asarray(metrics["acquisition_gap_before"], bool))
    valid = ~np.asarray(metrics["eye_closed"], bool) & np.asarray(metrics["in_ws_coverage"], bool)
    for field in ("pupil_px", "pupil_z"):
        values = np.asarray(metrics[field], float).copy() if field in metrics else np.full(len(times), np.nan)
        values[~valid] = np.nan
        result[field] = values
    check_source(row)
    check_cancel(cancel)
    return result


def pupil_figure(data, normalized=False):
    fig = Figure(figsize=(11, 5), constrained_layout=True)
    ax = fig.subplots()
    values = data["pupil_z" if normalized else "pupil_px"]
    boundaries = np.r_[0, np.flatnonzero(data["gaps"])[np.flatnonzero(data["gaps"]) > 0], len(values)]
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        line, = ax.plot(data["time_s"][first:last], values[first:last], color="black", linewidth=.7)
        line.get_path().should_simplify = False
    for first, last in data["infusion_intervals_s"]:
        ax.axvspan(first, last, color="grey", alpha=.25)
    row = data["source"]
    ax.set(xlabel=data["time_label"], ylabel="Saved pupil diameter (z-score)" if normalized else "Pupil diameter (pixels)",
           title=f"{row['mouse_id']} / {row['session_id']} | Pupil dynamics")
    fig._preview_source = row
    return fig

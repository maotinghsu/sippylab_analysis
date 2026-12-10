"""Pupil dynamics with optional group-only blink cleanup and native exports."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from .infusion_dataset import load_dataset, load_sessions_slice, get_session
from .infusion_group_cache import session_revision_key
from .infusion_group_traces import check_source
from .video_storage import check_cancel
from .infusion_pupil_cleanup import clean_pupil
from .infusion_trimming import merged_ranges

_DEFAULT_LOAD_DATASET = load_dataset


def load_pupil_dynamics(row, cancel=lambda: False, cleanup=None, cache=None):
    check_source(row)
    check_cancel(cancel)
    if load_dataset is not _DEFAULT_LOAD_DATASET:
        session = get_session(load_dataset(row["path"]), row["raw_cell_id"], row["session_id"])
    else:
        rev_key = session_revision_key(row)
        cache_key = ("slice", "pupil", rev_key)

        def _load():
            dataset = load_sessions_slice(row["path"], [(row["raw_cell_id"], row["session_id"])], sections="pupil")
            return get_session(dataset, row["raw_cell_id"], row["session_id"])

        session = cache.get_or_compute(cache.sessions, cache_key, _load) if cache is not None else _load()
    result = clean_pupil(session, cleanup)
    times = result['ws_time_s']
    events = session["infusions"]["measured_WS"]
    starts, stops = np.asarray(events["onset_s"], float), np.asarray(events["offset_s"], float)
    link = session.get("metadata", {}).get("baseline_reference", {})
    onset = float(starts[0]) if len(starts) else -float(link.get("elapsed_from_infusion_s", 0))
    label = "Seconds from first measured infusion onset" if len(starts) or link else "Seconds from recording start"
    result.update(source=dict(row), time_s=times-onset, time_label=label,
        infusion_intervals_s=np.column_stack((starts-onset, stops-onset)),
        measured_onset_s=float(starts[0]) if len(starts) else None,
        exclusion_intervals_s=[(a-onset, b-onset) for a, b in
            merged_ranges(session.get('qc_exclusions', {}).get('intervals', []), 'pupil')])
    check_source(row)
    check_cancel(cancel)
    return result


def interpolation_overlay(values, mask):
    """Include neighboring anchors so even a one-frame fill is visible."""
    visible = mask.copy()
    visible[1:] |= mask[:-1]
    visible[:-1] |= mask[1:]
    return np.where(visible, values, np.nan)


def export_pupil(data, path):
    """Save exactly the applied native samples and auditable cleanup settings."""
    check_source(data['source'])
    path = Path(path).with_suffix('.csv')
    columns = {key: data[key] for key in ('ws_time_s', 'time_s', 'original_pupil_px',
        'pupil_px', 'original_pupil_z', 'pupil_z', 'removed',
        'interpolated_pupil_px', 'interpolated_pupil_z', 'gaps', 'connections')}
    provenance = dict(schema='infusion_group_pupil_cleanup_v1', source=data['source'],
        parameters=data['parameters'], outcomes=data['outcomes'],
        effective_intervals_s=data['effective_intervals_s'], time_label=data['time_label'],
        interpolation='linear on WaveSurfer timestamps; maximum span includes both anchors',
        normalization='saved pre-infusion baseline; not recomputed')
    encoded = json.dumps(provenance, indent=2, ensure_ascii=False,
                         default=lambda value: value.item() if isinstance(value, np.generic) else str(value))
    check_source(data['source'])
    pd.DataFrame(columns).to_csv(path, index=False)
    path.with_suffix('.json').write_text(encoded, encoding='utf-8')
    return path


def pupil_figure(data, normalized=False):
    fig = Figure(figsize=(11, 5), constrained_layout=True)
    ax = fig.subplots()
    field = "pupil_z" if normalized else "pupil_px"
    values = data[field]
    connections = data.get('connections')
    breaks = np.flatnonzero(~connections[:-1]) + 1 if connections is not None else np.flatnonzero(data['gaps'])
    boundaries = np.unique(np.r_[0, breaks, len(values)])
    interpolated = data.get('interpolated_' + field, np.zeros(len(values), bool))
    overlay = interpolation_overlay(values, interpolated)
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        line, = ax.plot(data["time_s"][first:last], values[first:last], color="black", linewidth=.7)
        line.get_path().should_simplify = False
        if interpolated[first:last].any():
            line, = ax.plot(data['time_s'][first:last], overlay[first:last], color='#007c91',
                            linewidth=1.3, linestyle='--', label='Interpolated blink' if not ax.get_legend_handles_labels()[0] else None)
            line.get_path().should_simplify = False
    for first, last in data["infusion_intervals_s"]:
        ax.axvspan(first, last, color="grey", alpha=.25)
    row = data["source"]
    enabled = data.get('parameters', {}).get('enabled', False)
    ax.set(xlabel=data["time_label"], ylabel="Saved pupil diameter (z-score)" if normalized else "Pupil diameter (pixels)",
           title=f"{row['mouse_id']} / {row['session_id']} | Pupil dynamics" + (' | Blink cleanup applied' if enabled else ''))
    if interpolated.any():
        ax.legend()
    fig._preview_source = row
    return fig

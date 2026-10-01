"""Shared validation and coordinate helpers for retained sweep intervals."""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WaveSurferTrim:
    """Half-open retained interval ``[start_sample, stop_sample)``."""

    start_sample: int
    stop_sample: int
    ws_fs: float

    @property
    def start_sec(self):
        return self.start_sample / self.ws_fs

    @property
    def stop_sec(self):
        return self.stop_sample / self.ws_fs

    @property
    def n_samples(self):
        return self.stop_sample - self.start_sample


@dataclass(frozen=True)
class CameraTrim:
    """Camera-frame bounds corresponding to a :class:`WaveSurferTrim`."""

    start_frame: int
    stop_frame: int
    local_offset_ws: float

    @property
    def n_frames(self):
        return self.stop_frame - self.start_frame


def resolve_ws_trim(trimmed_time, n_samples, ws_fs):
    """Validate ``Trimmed_time`` and return clamped WaveSurfer sample bounds.

    Missing, non-finite, reversed, or empty intervals are errors.  The stop is
    clamped to the available signal because acquisition metadata can extend by
    a sub-sample rounding difference.
    """
    try:
        values = np.asarray(trimmed_time, dtype=float).ravel()
    except (TypeError, ValueError) as exc:
        raise ValueError("Trimmed_time is not a numeric [start, stop] interval") from exc
    if values.size < 2 or not np.isfinite(values[:2]).all():
        raise ValueError("Trimmed_time requires two finite values")
    start_sec, stop_sec = map(float, values[:2])
    if start_sec < 0 or stop_sec <= start_sec:
        raise ValueError("Trimmed_time must satisfy 0 <= start < stop")
    if not np.isfinite(ws_fs) or float(ws_fs) <= 0 or int(n_samples) <= 0:
        raise ValueError("signal length and WaveSurfer sampling rate must be positive")
    start = max(0, int(round(start_sec * float(ws_fs))))
    stop = min(int(n_samples), int(round(stop_sec * float(ws_fs))))
    if stop <= start:
        raise ValueError("Trimmed_time does not overlap the available signal")
    return WaveSurferTrim(start, stop, float(ws_fs))


def resolve_camera_trim(ws_trim, alignment, n_frames):
    """Map a WaveSurfer trim interval into clamped camera-frame bounds."""
    if int(n_frames) <= 0:
        raise ValueError("camera recording has no frames")
    start_f = int(np.ceil(float(alignment.ws_to_cam(ws_trim.start_sample))))
    stop_f = int(np.ceil(float(alignment.ws_to_cam(ws_trim.stop_sample))))
    start_f = min(max(start_f, 0), int(n_frames))
    stop_f = min(max(stop_f, 0), int(n_frames))
    if stop_f <= start_f:
        raise ValueError("Trimmed_time does not overlap the camera recording")
    local_offset = (alignment.offset_ws
                    + alignment.slope_ws_per_frame * start_f)
    return CameraTrim(start_f, stop_f, float(local_offset))


def event_rows_in_trim(events, ws_trim, local_ws=False, cam_start=None,
                       cam_stop=None):
    """Filter a pre-aligned event table to the retained interval.

    The returned frame is copied.  ``local_ws`` subtracts the retained
    WaveSurfer origin; ``cam_start`` subtracts the retained camera origin from
    finite ``cam0_index`` values.
    """
    if events is None or 'Wavesurfer' not in events.columns:
        raise ValueError("pre-aligned events require a Wavesurfer column")
    out = events.copy()
    ws = pd.to_numeric(out['Wavesurfer'], errors='coerce').to_numpy(float)
    keep = (np.isfinite(ws) & (ws >= ws_trim.start_sample)
            & (ws < ws_trim.stop_sample))
    if (cam_start is not None and cam_stop is not None
            and 'cam0_index' in out.columns):
        cam = pd.to_numeric(out['cam0_index'], errors='coerce').to_numpy(float)
        # Outcome rows can lack a WaveSurfer sample while still carrying the
        # timestamp-aligned camera frame needed for trial grouping.
        keep |= (~np.isfinite(ws) & np.isfinite(cam)
                 & (cam >= int(cam_start)) & (cam < int(cam_stop)))
    out = out.loc[keep].copy()
    if local_ws:
        out['Wavesurfer'] = (pd.to_numeric(
            out['Wavesurfer'], errors='coerce') - ws_trim.start_sample)
    if cam_start is not None and 'cam0_index' in out.columns:
        out['cam0_index'] = (pd.to_numeric(
            out['cam0_index'], errors='coerce') - int(cam_start))
    return out.reset_index(drop=True)


def complete_event_indices(indices, ws_trim, pre_sec, post_sec):
    """Keep absolute WS events whose complete epoch lies inside the trim."""
    pre = int(round(float(pre_sec) * ws_trim.ws_fs))
    post = int(round(float(post_sec) * ws_trim.ws_fs))
    return [int(i) for i in indices
            if np.isfinite(i)
            and int(i) - pre >= ws_trim.start_sample
            and int(i) + post < ws_trim.stop_sample]

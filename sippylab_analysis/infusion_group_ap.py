"""Configurable AP removal for infusion groups, on the original sample clock."""
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np
from scipy.signal import find_peaks

from .infusion_group_traces import finite_runs
from .video_storage import check_cancel


@dataclass(frozen=True)
class APRemovalParameters:
    dvdt_threshold: float = 15.
    pre_buffer_ms: float = .5
    post_buffer_ms: float = 1.
    min_separation_ms: float = 2.
    onset_search_ms: float = 5.
    peak_search_ms: float = 5.
    recovery_search_ms: float = 20.

    @classmethod
    def for_cell_type(cls, cell_type):
        return cls(dvdt_threshold=10., pre_buffer_ms=1.5, post_buffer_ms=2.5) if cell_type == "CIN" else cls()

    def validate(self):
        values = asdict(self)
        if not np.isfinite(list(values.values())).all():
            raise ValueError("AP settings must be finite")
        for key, value in values.items():
            if value < 0 or (value == 0 and key not in {"pre_buffer_ms", "post_buffer_ms"}):
                raise ValueError(f"AP {key} must be {'nonnegative' if 'buffer' in key else 'positive'}")


def recording_key(row):
    """Separate recordings and source revisions without saving paths in Qt settings."""
    identity = [row.get(k) for k in ("path", "file_size", "file_mtime_ns", "mouse_id",
                                    "recording_date", "raw_cell_id", "session_id", "cell_type")]
    return hashlib.sha256(json.dumps(identity, ensure_ascii=True).encode()).hexdigest()


def parameters_for_row(row):
    config = row.get("ap_removal")
    parameters = APRemovalParameters(**config) if config is not None else APRemovalParameters.for_cell_type(row["cell_type"])
    parameters.validate()
    return parameters


def remove_action_potentials(values, fs, parameters, cancel=lambda: False):
    """Return cleaned Vm and sample-index provenance; never bridge finite runs."""
    parameters.validate()
    if not np.isfinite(fs) or fs < 500:
        raise ValueError("AP removal requires sampling rate >=500 Hz")
    values = np.asarray(values, float)
    clean = np.full(values.shape, np.nan)
    peaks, onsets, recoveries, cuts, flags, merged = [], [], [], [], [], []
    samples = lambda ms: max(1, int(np.ceil(ms*fs/1000)))
    pre = int(np.ceil(parameters.pre_buffer_ms*fs/1000))
    post = int(np.ceil(parameters.post_buffer_ms*fs/1000))
    for start, stop in finite_runs(values):
        check_cancel(cancel)
        segment = values[start:stop]
        if len(segment) < 3:
            continue
        clean[start:stop] = segment
        dvdt = np.gradient(segment)/(1000/fs)
        upstrokes, _ = find_peaks(dvdt, height=parameters.dvdt_threshold,
                                 distance=samples(parameters.min_separation_ms))
        voltage_peaks, _ = find_peaks(segment)
        seen, segment_cuts = set(), []
        for up in upstrokes:
            check_cancel(cancel)
            end = min(len(segment), up+samples(parameters.peak_search_ms)+1)
            index = np.searchsorted(voltage_peaks, up)
            peak = int(voltage_peaks[index]) if index < len(voltage_peaks) and voltage_peaks[index] < end else int(up+np.argmax(segment[up:end]))
            if peak in seen:
                continue
            seen.add(peak)
            reasons = []
            lower = max(0, up-samples(parameters.onset_search_ms))
            crossings = np.flatnonzero(dvdt[lower:up+1] < parameters.dvdt_threshold)
            onset = int(lower+crossings[-1]) if len(crossings) else lower
            if not len(crossings):
                reasons.append("onset_search_limit")
            end = min(len(segment), peak+samples(parameters.recovery_search_ms)+1)
            crossings = np.flatnonzero(segment[peak+1:end] <= segment[onset])
            recovery = int(peak+1+crossings[0]) if len(crossings) else end-1
            if not len(crossings):
                reasons.append("recovery_search_limit")
            lo, hi = max(0, onset-pre), min(len(segment), recovery+post+1)
            if lo == 0 or hi == len(segment):
                reasons.append("missing_interpolation_anchor")
            peaks.append(start+peak)
            onsets.append(start+onset)
            recoveries.append(start+recovery)
            cuts.append([start+lo, start+hi])
            flags.append("; ".join(reasons))
            segment_cuts.append((lo, hi))
        combined = []
        for lo, hi in sorted(segment_cuts):
            if combined and lo <= combined[-1][1]:
                combined[-1][1] = max(combined[-1][1], hi)
            else:
                combined.append([lo, hi])
        for lo, hi in combined:
            merged.append([start+lo, start+hi])
            if lo == 0 or hi == len(segment):
                clean[start+lo:start+hi] = np.nan
            else:
                clean[start+lo:start+hi] = np.interp(np.arange(lo, hi), [lo-1, hi], segment[[lo-1, hi]])
    info = dict(parameters=asdict(parameters), method="upstroke threshold to voltage recovery; padded linear interpolation",
                sampling_rate_hz=float(fs), peak_indices=np.asarray(peaks, dtype=np.int64),
                onset_indices=np.asarray(onsets, dtype=np.int64), recovery_indices=np.asarray(recoveries, dtype=np.int64),
                removal_windows=np.asarray(cuts, dtype=np.int64).reshape(-1, 2),
                merged_windows=np.asarray(merged, dtype=np.int64).reshape(-1, 2), flags=flags,
                window_convention="half-open native sample indices", flagged_spikes=sum(bool(f) for f in flags))
    return clean, info

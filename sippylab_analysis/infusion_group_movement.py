"""Reviewed movement onsets on the saved infusion WaveSurfer clock."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Optional

import numpy as np

from .infusion_dataset import get_session, load_dataset, load_sessions_slice
from .infusion_group_cache import session_revision_key
from .infusion_group_traces import check_source, lfp_preview

_DEFAULT_LOAD_DATASET = load_dataset
from .infusion_group_identity import group_unit, unit_type, trial_fields, contributing_mice, lfp_group_records
from .infusion_group_membership import (GroupExclusions, group_regions, matches_group,
                                        has_valid_group_metadata, is_none_group_value)
from .infusion_trimming import analysis_view
from .video_storage import check_cancel


MOVEMENT_TYPES = ("whisker", "face")
MOVEMENT_PERIODS = ("pre", "early", "late")
MOVEMENT_POST_PERIODS = ("pre", "post")
MOVEMENT_POST_MODES = ("early_late", "post")
MOVEMENT_POST_MODE_LABELS = {
    "early_late": "Separate Early / Late POST",
    "post": "Entire POST",
}
GROUP_TRACE_HZ = 1000.


@dataclass(frozen=True)
class MovementGroupParameters:
    min_events_per_unit_period: int = 5
    early_start_min: float = 0.0
    early_end_min: float = 1.5
    late_start_min: float = 1.5
    late_end_min: Optional[float] = None
    post_mode: str = "early_late"

    @classmethod
    def from_value(cls, value=None):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            defaults = asdict(cls())
            cleaned = {}
            for key, default in defaults.items():
                if key not in value:
                    continue
                item = value[key]
                if key == "min_events_per_unit_period":
                    cleaned[key] = int(item) if isinstance(item, np.integer) else item
                elif key == "late_end_min" and item is None:
                    cleaned[key] = None
                elif key == "post_mode":
                    if isinstance(item, bytes):
                        cleaned[key] = item.decode("utf-8")
                    elif isinstance(item, np.str_):
                        cleaned[key] = str(item)
                    else:
                        cleaned[key] = item
                elif isinstance(item, np.number) and not isinstance(item, np.bool_):
                    cleaned[key] = float(item)
                else:
                    cleaned[key] = item
            return cls(**cleaned)
        return cls()

    def validate(self):
        if not isinstance(self.post_mode, str) or self.post_mode not in MOVEMENT_POST_MODES:
            raise ValueError("Movement post mode must be 'early_late' or 'post'")
        if (isinstance(self.min_events_per_unit_period, (bool, np.bool_))
                or not isinstance(self.min_events_per_unit_period, (int, np.integer))
                or int(self.min_events_per_unit_period) < 1):
            raise ValueError("Minimum movement events must be a positive integer")
        for name in ("early_start_min", "early_end_min", "late_start_min"):
            val = getattr(self, name)
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.number)) or not np.isfinite(val):
                raise ValueError("Movement stage bounds must be finite numbers")
        if float(self.early_start_min) < 0 or float(self.early_end_min) <= float(self.early_start_min):
            raise ValueError("Early period must satisfy 0 <= start < end (min)")
        if float(self.late_start_min) < 0:
            raise ValueError("Late period start must be nonnegative (min)")
        if self.late_end_min is not None:
            if (isinstance(self.late_end_min, (bool, np.bool_))
                    or not isinstance(self.late_end_min, (int, float, np.number))
                    or not np.isfinite(self.late_end_min)):
                raise ValueError("Late period end must be finite or omitted for end of session")
            if float(self.late_end_min) <= float(self.late_start_min):
                raise ValueError("Late period must satisfy start < end (min)")


def movement_periods(parameters=None):
    p = MovementGroupParameters.from_value(parameters)
    return MOVEMENT_POST_PERIODS if p.post_mode == "post" else MOVEMENT_PERIODS


def group_movement_periods(group):
    if isinstance(group, dict):
        explicit = group.get("periods")
        if explicit:
            return tuple(str(p) for p in explicit)
        if group.get("post_mode") == "post":
            return MOVEMENT_POST_PERIODS
        pp = group.get("period_parameters")
        if pp is not None:
            return movement_periods(pp)
        if "post_mean" in group and "early_mean" not in group:
            return MOVEMENT_POST_PERIODS
    return MOVEMENT_PERIODS


def movement_period_labels(parameters=None):
    p = MovementGroupParameters.from_value(parameters)
    late_label = (f"Late ({float(p.late_start_min):g} min–end)"
                  if p.late_end_min is None
                  else f"Late ({float(p.late_start_min):g}–{float(p.late_end_min):g} min)")
    return {
        "pre": "PRE",
        "post": "POST",
        "early": f"Early ({float(p.early_start_min):g}–{float(p.early_end_min):g} min)",
        "late": late_label,
        "followup": "Later follow-up",
    }


MOVEMENT_PERIOD_LABELS = movement_period_labels()


@dataclass(frozen=True)
class MovementParameters:
    threshold_z: float = 3.
    min_iti_s: float = 1.
    baseline_s: float = .2
    baseline_max_z: float = .2
    epoch_pre_s: float = 1.
    epoch_post_s: float = 2.
    epoch_baseline_start_s: float = -1.
    epoch_baseline_end_s: float = -.5

    def validate(self):
        values = np.asarray(list(asdict(self).values()), float)
        if not np.isfinite(values).all():
            raise ValueError("Movement criteria must be finite")
        if self.threshold_z <= 0 or self.min_iti_s < 0 or self.baseline_s <= 0:
            raise ValueError("Movement threshold/baseline must be positive; separation cannot be negative")
        if self.epoch_pre_s <= 0 or self.epoch_post_s <= 0:
            raise ValueError("Movement epoch extents must be positive")
        if not -self.epoch_pre_s <= self.epoch_baseline_start_s < self.epoch_baseline_end_s <= 0:
            raise ValueError("Epoch baseline must lie inside the pre-event epoch")


def review_signature(row, parameters):
    """Review identity changes when source, masks, or detection criteria change."""
    # Event-aligned Vm/LFP epoch extents and baseline tweaks do not alter camera onset detection QC.
    criteria = dict(
        asdict(parameters),
        epoch_pre_s=1.0,
        epoch_post_s=2.0,
        epoch_baseline_start_s=-1.0,
        epoch_baseline_end_s=-0.5,
    )
    payload = dict(path=row["path"], size=row["file_size"], mtime=row["file_mtime_ns"],
                   cell=row["raw_cell_id"], session=row["session_id"], criteria=criteria)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _coverage(times, valid, bounds, nominal):
    """Frame-centred valid exposure, capped so camera gaps never become exposure."""
    if not len(times):
        return 0.
    start, stop = bounds
    midpoint = (times[:-1]+times[1:])/2
    left = np.maximum(np.r_[times[0]-nominal/2, midpoint], times-nominal/2)
    right = np.minimum(np.r_[midpoint, times[-1]+nominal/2], times+nominal/2)
    width = np.maximum(0., np.minimum(right[valid], stop)-np.maximum(left[valid], start))
    return float(np.sum(width))


def _nominal_step(times):
    steps = np.diff(times)
    steps = steps[np.isfinite(steps) & (steps > 0)]
    return float(np.median(steps)) if len(steps) else np.nan


def movement_signals(session, reference_session=None):
    """Return masked camera signals; no tracking, alignment, or DLC rerun."""
    metrics = analysis_view(session)["video_metrics"]
    times = np.asarray(metrics["ws_time_s"], float)
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Movement detection requires increasing aligned camera times")
    nominal = _nominal_step(times)
    if not np.isfinite(nominal) or nominal <= 0:
        raise ValueError("Cannot determine camera frame spacing")
    eligible = np.asarray(metrics["in_ws_coverage"], bool)
    adjacent = np.r_[False, np.diff(times) <= 1.5*nominal]
    signals = {}
    for name in ("whisker", "face"):
        values = np.asarray(metrics[name+"_z"], float).copy()
        values[~adjacent | np.asarray(metrics["acquisition_gap_before"], bool)] = np.nan
        signals[name] = values
    for values in signals.values():
        values[~eligible] = np.nan
    return times, nominal, signals


def detect_onsets(times, values, nominal, parameters):
    """Legacy threshold + quiet-baseline rule, evaluated in actual WS seconds."""
    parameters.validate()
    valid = np.isfinite(values)
    found = []
    last = -np.inf
    for i, when in enumerate(times):
        if not valid[i] or values[i] <= parameters.threshold_z or when-last < parameters.min_iti_s:
            continue
        begin = when-parameters.baseline_s
        prior = (times < when) & (times >= begin)
        if not prior.any() or not valid[prior].all():
            continue
        if _coverage(times, valid & prior, (begin, when), nominal) + 1e-9 < .8*parameters.baseline_s:
            continue
        if np.mean(values[prior & valid]) >= parameters.baseline_max_z:
            continue
        found.append(i)
        last = when
    return np.asarray(found, dtype=int)


def detect_recording(session, parameters, reference_session=None):
    times, nominal, signals = movement_signals(session, reference_session)
    onsets = {name: detect_onsets(times, values, nominal, parameters) for name, values in signals.items()}
    return dict(time_s=times, nominal_s=nominal, signals=signals, onsets=onsets,
                criteria=asdict(parameters),
                infusion_intervals_s=np.column_stack((
                    np.asarray(session["infusions"]["measured_WS"]["onset_s"], float),
                    np.asarray(session["infusions"]["measured_WS"]["offset_s"], float))))


def _load_movement_preview_sessions(row, sections="movement_qc", cache=None):
    if load_dataset is not _DEFAULT_LOAD_DATASET:
        dataset = load_dataset(row["path"])
        session = get_session(dataset, row["raw_cell_id"], row["session_id"])
        link = session["metadata"].get("baseline_reference", {})
        reference = (get_session(dataset, row["raw_cell_id"], link["session_id"])
                     if link.get("role") == "followup" else None)
        return session, reference
    rev_key = session_revision_key(row)
    cache_key = ("slice", sections, rev_key)

    def _load():
        dataset = load_sessions_slice(row["path"], [(row["raw_cell_id"], row["session_id"])], sections=sections)
        session = get_session(dataset, row["raw_cell_id"], row["session_id"])
        link = session["metadata"].get("baseline_reference", {})
        reference = (get_session(dataset, row["raw_cell_id"], link["session_id"])
                     if link.get("role") == "followup" else None)
        return session, reference

    if cache is not None:
        return cache.get_or_compute(cache.sessions, cache_key, _load)
    return _load()


def load_movement_review(row, parameters, cancel=lambda: False, cache=None):
    check_cancel(cancel)
    check_source(row)
    session, reference = _load_movement_preview_sessions(row, "movement_qc", cache=cache)
    result = detect_recording(session, parameters, reference)
    check_cancel(cancel)
    return result


def _recording_end_s(session):
    ws_meta = session.get("wavesurfer", {})
    fs = float(ws_meta.get("sampling_rate_hz", 0.0) or 0.0)
    end_s = 0.0
    view = analysis_view(session)
    ws_view = view.get("wavesurfer", {})
    if fs > 0:
        for container in (ws_meta, ws_view):
            for field in ("vm_mV", "lfp_uV"):
                if field in container and len(container[field]):
                    end_s = max(end_s, float(len(container[field])) / fs)
    metrics = view.get("video_metrics")
    if metrics is not None and "ws_time_s" in metrics:
        times = np.asarray(metrics["ws_time_s"], float)
        finite = times[np.isfinite(times)]
        if len(finite):
            nominal = float(np.median(np.diff(finite))) if len(finite) > 1 else 0.0
            end_s = max(end_s, float(finite[-1]) + max(0.0, nominal / 2.0))
    return end_s


def _recording_timing(session):
    recording_end_s = _recording_end_s(session)
    link = session.get("metadata", {}).get("baseline_reference", {})
    if link.get("role") == "followup":
        return dict(
            is_followup=True,
            first_infusion_s=-float(link.get("elapsed_from_infusion_s", 0.0)),
            post_start_s=0.0,
            recording_end_s=recording_end_s,
        )
    events = session["infusions"]["measured_WS"]
    starts = np.asarray(events["onset_s"], float)
    stops = np.asarray(events["offset_s"], float)
    first_infusion = float(starts[0])
    post_start = float(stops[-1])
    end_s = max(post_start, recording_end_s)
    return dict(
        is_followup=False,
        first_infusion_s=first_infusion,
        post_start_s=post_start,
        recording_end_s=end_s,
    )


def _period_bounds_from_timing(timing, movement_group_parameters=None):
    if timing.get("is_followup"):
        return dict(followup=(0.0, float(timing["recording_end_s"])))
    mgp = MovementGroupParameters.from_value(movement_group_parameters)
    mgp.validate()
    first_infusion = float(timing["first_infusion_s"])
    post_start = float(timing["post_start_s"])
    end_s = max(post_start, float(timing["recording_end_s"]))
    pre = (0.0, max(0.0, first_infusion))
    if mgp.post_mode == "post":
        return dict(pre=pre, post=(post_start, end_s))
    early_lo = min(end_s, post_start + float(mgp.early_start_min) * 60.0)
    early_hi = min(end_s, post_start + float(mgp.early_end_min) * 60.0)
    early = (early_lo, max(early_lo, early_hi))
    late_lo = min(end_s, post_start + float(mgp.late_start_min) * 60.0)
    late_hi = end_s if mgp.late_end_min is None else min(end_s, post_start + float(mgp.late_end_min) * 60.0)
    late = (late_lo, max(late_lo, late_hi))
    return dict(pre=pre, early=early, late=late)


def event_periods(session, group_parameters=None, movement_group_parameters=None):
    return _period_bounds_from_timing(_recording_timing(session), movement_group_parameters)


def _rate(times, valid, onset_times, bounds, nominal, min_coverage):
    span = float(bounds[1]-bounds[0])
    if span <= 0:
        return dict(count=0, valid_duration_s=0.0, coverage=0.0, rate_hz=np.nan,
                    reason="Insufficient valid camera coverage")
    seconds = min(span, max(0., _coverage(times, valid, bounds, nominal)))
    count = int(np.sum((onset_times >= bounds[0]) & (onset_times < bounds[1])))
    coverage = seconds/span
    reason = "" if coverage + 1e-9 >= min_coverage and seconds > 0 else "Insufficient valid camera coverage"
    return dict(count=count, valid_duration_s=seconds, coverage=coverage,
                rate_hz=count/seconds if not reason else np.nan, reason=reason)


def _epoch(values, fs, when, bounds, parameters):
    """Full, finite native epoch; group grid is only an interpolation for pooling."""
    start, stop = when-parameters.epoch_pre_s, when+parameters.epoch_post_s
    if start < bounds[0]-1e-9 or stop > bounds[1]+1e-9:
        return None, "Epoch crosses period boundary"
    lo, hi = int(np.floor(start*fs+1e-9)), int(np.ceil(stop*fs-1e-9))+1
    if lo < 0 or hi > len(values) or hi <= lo:
        return None, "Epoch crosses recording boundary"
    segment = np.asarray(values[lo:hi], float)
    if not np.isfinite(segment).all():
        return None, "Epoch crosses signal/QC gap"
    relative = np.arange(lo, hi)/fs-when
    baseline = (relative >= parameters.epoch_baseline_start_s-1e-9) & (relative <= parameters.epoch_baseline_end_s+1e-9)
    if not baseline.any():
        return None, "No pre-event baseline samples"
    grid = np.arange(-round(parameters.epoch_pre_s*GROUP_TRACE_HZ),
                     round(parameters.epoch_post_s*GROUP_TRACE_HZ)+1)/GROUP_TRACE_HZ
    return np.interp(grid, relative, segment-np.mean(segment[baseline])), ""


def _populate_movement_periods(movement, movement_group_parameters, min_coverage):
    mgp = MovementGroupParameters.from_value(movement_group_parameters)
    mgp.validate()
    timing = movement["timing"]
    bounds = _period_bounds_from_timing(timing, mgp)
    first_infusion = float(timing["first_infusion_s"])
    events = []
    for name in MOVEMENT_TYPES:
        info = movement["types"].get(name)
        if not info or info.get("review") != "approved":
            continue
        cache = info["all_epochs"]
        times = np.asarray(cache["times_s"], float)
        valid = np.asarray(cache["valid"], bool)
        nominal = float(cache["nominal_s"])
        onset_times = np.asarray(cache["onset_times_s"], float)
        frame_indices = np.asarray(cache["onset_frame_indices"], int)
        periods = {
            period: dict(_rate(times, valid, onset_times, span, nominal, float(min_coverage)), traces={})
            for period, span in bounds.items()
        }
        collected = {period: defaultdict(list) for period in bounds}
        epochs = cache.get("epochs", {})
        trace_lookup = {
            signal: dict(zip(np.asarray(ep["event_indices"], int).tolist(), np.asarray(ep["traces"], float)))
            for signal, ep in epochs.items()
        }
        for ev_pos in range(len(onset_times)):
            when = float(onset_times[ev_pos])
            matching_periods = [key for key, span in bounds.items() if span[0] <= when < span[1]]
            if not matching_periods:
                period_label = "pre_infusion" if when < first_infusion else "infusion_or_other"
            elif len(matching_periods) == 1:
                period_label = matching_periods[0]
            else:
                period_label = "+".join(matching_periods)
            event = dict(
                type=name,
                frame_index=int(frame_indices[ev_pos]),
                ws_time_s=when,
                relative_to_first_infusion_s=when - first_infusion,
                period=period_label,
                signal_status={},
                epoch_index={},
            )
            for period in matching_periods:
                for signal, ep in epochs.items():
                    status = ep["status"][ev_pos] if ev_pos < len(ep["status"]) else ""
                    prev_status = event["signal_status"].get(signal)
                    if prev_status != "included" and status:
                        event["signal_status"][signal] = status
                    trace = trace_lookup[signal].get(ev_pos)
                    if trace is not None:
                        idx_key = f"{signal}_{period}" if len(matching_periods) > 1 else signal
                        event["epoch_index"][idx_key] = len(collected[period][signal])
                        if signal not in event["epoch_index"]:
                            event["epoch_index"][signal] = len(collected[period][signal])
                        collected[period][signal].append(trace)
            events.append(event)
        for period in bounds:
            for signal, traces in collected[period].items():
                arr = np.asarray(traces, float)
                periods[period]["traces"][signal] = dict(
                    count=len(arr),
                    mean=np.mean(arr, axis=0),
                    # Kept per event so export can include each approved aligned epoch.
                    events=arr,
                )
        if isinstance(info.get("periods"), dict):
            info["periods"].clear()
            info["periods"].update(periods)
        else:
            info["periods"] = periods
    movement["events"] = events
    movement["period_parameters"] = asdict(mgp)


def analyze_movement(session, row, parameters, group_parameters, processed, approvals,
                     cancel=lambda: False, reference_session=None, movement_group_parameters=None, cache=None):
    signature = review_signature(row, parameters)
    for name in MOVEMENT_TYPES:
        if approvals.get(name, {}).get("signature") != signature or approvals[name]["status"] not in {"approved", "rejected"}:
            raise ValueError(f"Movement QC pending for {row['session_id']} / {name}")
    mgp = MovementGroupParameters.from_value(movement_group_parameters)
    mgp.validate()
    if cache is not None:
        det_key = (
            session_revision_key(row),
            float(parameters.threshold_z),
            float(parameters.min_iti_s),
            float(parameters.baseline_s),
            float(parameters.baseline_max_z),
        )
        detection = cache.get_or_compute(
            cache.movement_detection,
            det_key,
            lambda: detect_recording(session, parameters, reference_session),
        )
    else:
        detection = detect_recording(session, parameters, reference_session)
    timing = _recording_timing(session)
    first_infusion = float(timing["first_infusion_s"])
    times, nominal = detection["time_s"], detection["nominal_s"]
    metrics = analysis_view(session)["video_metrics"]
    frame_ids = np.asarray(metrics["frame_index"]) if "frame_index" in metrics else np.arange(len(times))
    fs = float(session["wavesurfer"]["sampling_rate_hz"])
    trace_time_s = (np.arange(-round(parameters.epoch_pre_s * GROUP_TRACE_HZ),
                              round(parameters.epoch_post_s * GROUP_TRACE_HZ) + 1) / GROUP_TRACE_HZ)
    if timing["is_followup"]:
        followup_span = (0.0, float(timing["recording_end_s"]))
    else:
        pre_span = (0.0, max(0.0, first_infusion))
        post_start = float(timing["post_start_s"])
        post_span = (post_start, max(post_start, float(timing["recording_end_s"])))
    types = {}
    for name in MOVEMENT_TYPES:
        check_cancel(cancel)
        if approvals[name]["status"] == "rejected":
            types[name] = dict(review="rejected", candidate_count=len(detection["onsets"][name]), periods={})
            continue
        indices = detection["onsets"][name]
        onset_times = times[indices]
        valid = np.isfinite(detection["signals"][name])
        epochs_by_signal = {
            signal: dict(event_indices=[], traces=[], status=[""] * len(indices))
            for signal in processed
        }
        for ev_pos, index in enumerate(indices):
            when = float(times[index])
            if timing["is_followup"]:
                epoch_bounds = followup_span if followup_span[0] <= when < followup_span[1] else None
            elif 0.0 <= when < first_infusion:
                epoch_bounds = pre_span
            elif post_span[0] <= when < post_span[1]:
                epoch_bounds = post_span
            else:
                epoch_bounds = None
            if epoch_bounds is not None:
                for signal, values in processed.items():
                    trace, reason = _epoch(values, fs, when, epoch_bounds, parameters)
                    epochs_by_signal[signal]["status"][ev_pos] = reason or "included"
                    if trace is not None:
                        epochs_by_signal[signal]["event_indices"].append(ev_pos)
                        epochs_by_signal[signal]["traces"].append(trace)
        for signal in list(epochs_by_signal):
            ep = epochs_by_signal[signal]
            ep["event_indices"] = np.asarray(ep["event_indices"], dtype=int)
            ep["traces"] = (np.asarray(ep["traces"], dtype=float)
                            if ep["traces"] else np.empty((0, len(trace_time_s)), float))
        all_epochs = dict(
            times_s=times,
            valid=valid,
            nominal_s=float(nominal),
            onset_times_s=onset_times,
            onset_frame_indices=np.asarray(frame_ids[indices], dtype=int),
            epochs=epochs_by_signal,
        )
        duration = group_parameters.movement_interval_s
        first = int(np.floor((times[0]-first_infusion)/duration))
        last = int(np.ceil((times[-1]+nominal/2-first_infusion)/duration))
        starts = np.arange(first, last)*duration
        rates = [_rate(times, valid, onset_times, (start+first_infusion, start+duration+first_infusion),
                       nominal, group_parameters.min_coverage) for start in starts]
        bins = dict(start_s=starts, end_s=starts+duration, time_s=starts+duration/2, interval_s=duration)
        for field in ("count", "valid_duration_s", "coverage", "rate_hz", "reason"):
            bins[field] = [item[field] for item in rates]
        types[name] = dict(review="approved", candidate_count=len(indices), periods={}, bins=bins,
                           all_epochs=all_epochs)
    movement = dict(
        types=types,
        events=[],
        approvals=approvals,
        timing=timing,
        min_coverage=float(group_parameters.min_coverage),
        period_parameters=asdict(mgp),
        baseline_window_s=(float(parameters.epoch_baseline_start_s), float(parameters.epoch_baseline_end_s)),
        trace_time_s=trace_time_s,
        group_trace_hz=GROUP_TRACE_HZ,
    )
    _populate_movement_periods(movement, mgp, group_parameters.min_coverage)
    return movement


def reperiod_movement_records(records, movement_group_parameters, min_coverage=None):
    """Recalculate PRE/POST or PRE/Early/Late rates and aligned epochs in-memory using cached event detections."""
    mgp = MovementGroupParameters.from_value(movement_group_parameters)
    mgp.validate()
    for record in records:
        movement = record.get("movement")
        if not movement or record.get("linked_followup"):
            continue
        if "timing" not in movement:
            raise ValueError("Stored movement records lack timing metadata; re-run Movement-related analysis.")
        for info in movement.get("types", {}).values():
            if info.get("review") == "approved" and "all_epochs" not in info:
                raise ValueError("Stored movement records lack full event caches; re-run Movement-related analysis.")
        cov = movement.get("min_coverage", 0.8) if min_coverage is None else float(min_coverage)
        _populate_movement_periods(movement, mgp, cov)


def rebaseline_movement_records(records, baseline_start_s, baseline_end_s):
    """Re-baseline stored movement-aligned Vm/LFP epochs in-memory without touching raw files."""
    start_s, end_s = float(baseline_start_s), float(baseline_end_s)
    if not np.isfinite([start_s, end_s]).all() or start_s >= end_s or end_s > 0.0:
        raise ValueError("Movement baseline must satisfy -epoch_pre_s <= start < end <= 0")
    for record in records:
        movement = record.get("movement")
        if not movement:
            continue
        times = np.asarray(movement.get("trace_time_s", ()), float)
        if not len(times):
            continue
        if start_s < float(times[0]) - 1e-9:
            raise ValueError(
                f"Baseline start ({start_s:g} s) precedes stored movement epoch start ({float(times[0]):g} s)"
            )
        mask = (times >= start_s - 1e-9) & (times <= end_s + 1e-9)
        if not mask.any():
            raise ValueError("No pre-event baseline samples in selected baseline window")
        for info in movement.get("types", {}).values():
            for p_data in info.get("periods", {}).values():
                for tr in p_data.get("traces", {}).values():
                    ev = np.asarray(tr.get("events", ()), float)
                    if ev.ndim == 2 and len(ev) and ev.shape[1] == len(times):
                        rebased = ev - np.mean(ev[:, mask], axis=1, keepdims=True)
                        tr["events"] = rebased
                        tr["mean"] = np.mean(rebased, axis=0)
            for ep in info.get("all_epochs", {}).get("epochs", {}).values():
                ev = np.asarray(ep.get("traces", ()), float)
                if ev.ndim == 2 and len(ev) and ev.shape[1] == len(times):
                    ep["traces"] = ev - np.mean(ev[:, mask], axis=1, keepdims=True)
        movement["baseline_window_s"] = (start_s, end_s)


def _movement_record_sort_key(index, meta):
    acq = str(meta.get("acquisition_start") or "").strip()
    if not acq:
        for candidate in (meta.get("session_id", ""), meta.get("source_recording_id", "")):
            match = re.search(r"(\d{4}-\d{2}-\d{2})T(\d{2})[-:](\d{2})[-:](\d{2}(?:\.\d+)?)", str(candidate))
            if match:
                date_part, hh, mm, ss = match.groups()
                acq = f"{date_part}T{hh}:{mm}:{ss}"
                break
    source = str(meta.get("source_recording_id") or meta.get("session_id") or "")
    stem = Path(source).stem
    counter_match = re.search(r"_(\d+)$", stem) or re.search(r"^[Rr](\d+)$", stem)
    counter = int(counter_match[1]) if counter_match else float("inf")
    raw_cell = str(meta.get("raw_cell_id") or "")
    cell_num = int(raw_cell) if raw_cell.isdigit() else float("inf")
    return (str(meta.get("recording_date") or "9999"), acq or "9999", counter, cell_num, raw_cell, source, index)


def select_movement_interval_records(records, group_exclusions=None):
    """Select the first infusion per (mouse, treatment), allowing switched treatments in the same mouse."""
    exclusions = GroupExclusions.from_value(group_exclusions)
    primary_candidates = []
    seen_sources = set()
    for index, record in enumerate(records):
        if record.get("linked_followup"):
            continue
        meta = record["metadata"]
        if not exclusions.includes(meta, "rate") or is_none_group_value(meta.get("treatment")):
            continue
        types = record.get("movement", {}).get("types", {})
        if not any(info.get("review") == "approved" and info.get("bins") for info in types.values()):
            continue
        source_id = (str(meta.get("mouse_id", "")), str(meta.get("recording_date", "")),
                     str(meta.get("source_recording_id") or meta.get("session_id", "")))
        if source_id in seen_sources:
            continue
        seen_sources.add(source_id)
        primary_candidates.append((index, record, meta))
    primary_candidates.sort(key=lambda item: _movement_record_sort_key(item[0], item[2]))
    seen_treatments_by_mouse = defaultdict(set)
    selected_primary = []
    selected_session_keys = set()
    for _, record, meta in primary_candidates:
        mouse = str(meta.get("mouse_id", ""))
        treatment_norm = str(meta.get("treatment", "")).strip().casefold()
        if treatment_norm in seen_treatments_by_mouse[mouse]:
            continue
        seen_treatments_by_mouse[mouse].add(treatment_norm)
        selected_primary.append(record)
        selected_session_keys.add((str(meta.get("path", "")), str(meta.get("raw_cell_id", "")), str(meta.get("session_id", ""))))
    selected = list(selected_primary)
    for record in records:
        if not record.get("linked_followup"):
            continue
        meta = record["metadata"]
        if not exclusions.includes(meta, "rate") or is_none_group_value(meta.get("treatment")):
            continue
        ref_id = str(meta.get("baseline_reference", {}).get("session_id") or "")
        parent_key = (str(meta.get("path", "")), str(meta.get("raw_cell_id", "")), ref_id)
        if parent_key in selected_session_keys:
            selected.append(record)
    return selected


def build_movement_bin_groups(records, group_exclusions=None):
    """Use the first infusion per (mouse, treatment), allowing switched treatments in the same mouse."""
    from .infusion_group import mean_finite
    exclusions = GroupExclusions.from_value(group_exclusions)
    selected = select_movement_interval_records(records, exclusions)
    grouped = defaultdict(list)
    seen = set()
    for record in selected:
        meta = record["metadata"]
        identity = (meta["mouse_id"], meta["recording_date"], meta.get("source_recording_id") or meta["session_id"])
        for name, info in record.get("movement", {}).get("types", {}).items():
            if info.get("review") != "approved" or not info.get("bins") or (identity, name) in seen:
                continue
            seen.add((identity, name))
            grouped[(name, meta["treatment"], meta["dose_mg_kg"])].append((meta, info["bins"]))
    groups = []
    for (name, treatment, dose), members in sorted(grouped.items()):
        duration = members[0][1]["interval_s"]
        observed = np.concatenate([b["start_s"] for _, b in members])
        starts = np.arange(round(observed.min()/duration), round(observed.max()/duration)+1)*duration
        mice = defaultdict(list)
        for meta, bins in members:
            if bins["interval_s"] != duration:
                raise ValueError("Cannot group different movement intervals")
            mice[meta["mouse_id"]].append(bins)
        units = []
        for mouse, repeats in sorted(mice.items()):
            count, exposure = np.zeros(len(starts)), np.zeros(len(starts))
            contributions = np.zeros(len(starts), int)
            for bins in repeats:
                positions = np.searchsorted(starts, bins["start_s"])
                valid = np.isfinite(bins["rate_hz"])
                count[positions[valid]] += np.asarray(bins["count"])[valid]
                exposure[positions[valid]] += np.asarray(bins["valid_duration_s"])[valid]
                contributions[positions[valid]] += 1
            rate = np.divide(count, exposure, out=np.full(len(starts), np.nan), where=exposure > 0)
            units.append(dict(mouse_id=mouse, count=count, valid_duration_s=exposure, rate_hz=rate,
                              contributing_recordings=contributions))
        matrix = np.array([u["rate_hz"] for u in units])
        n, mean = np.isfinite(matrix).sum(axis=0), mean_finite(matrix)
        ss = np.where(np.isfinite(matrix), (matrix-mean)**2, 0).sum(axis=0)
        sem = np.sqrt(np.divide(ss, n*(n-1), out=np.full(len(starts), np.nan), where=n > 1))
        groups.append(dict(movement_type=name, treatment=treatment, dose_mg_kg=dose, unit_type="mouse",
            interval_s=duration, start_s=starts, end_s=starts+duration, time_s=starts+duration/2,
            units=units, mean=mean, sem=sem, contributing_mice=n))
    return groups


def _period_entry(periods_dict, period):
    if period in periods_dict:
        return periods_dict[period]
    if period in {"early", "late"} and "post" in periods_dict:
        return periods_dict["post"]
    return dict(count=0, valid_duration_s=0.0, coverage=0.0, rate_hz=np.nan, reason="Unavailable", traces={})


def build_movement_groups(records, parameters=None, group_exclusions=None):
    """Pool events within Vm cells/LFP trials and exposure within mice across PRE and POST or PRE, Early, and Late periods."""
    from .infusion_group import mean_finite, paired_statistics
    parameters = MovementGroupParameters.from_value(parameters)
    parameters.validate()
    active_periods = movement_periods(parameters)
    minimum = int(parameters.min_events_per_unit_period)
    exclusions = GroupExclusions.from_value(group_exclusions)
    grouped = defaultdict(list)
    lfp_members = {id(r) for r in lfp_group_records(records, exclusions)}
    for record in records:
        movement = record.get("movement")
        if not movement:
            continue
        meta = record["metadata"]
        if not exclusions.includes(meta, "rate") or is_none_group_value(meta.get("treatment")):
            continue
        for name, info in movement["types"].items():
            if info["review"] != "approved":
                continue
            grouped[("rate", name, meta["treatment"], meta["dose_mg_kg"], "", "")].append(record)
            for signal in ("vm", "lfp"):
                if not exclusions.includes(meta, signal) or not has_valid_group_metadata(meta, signal):
                    continue
                if signal == "lfp" and id(record) not in lfp_members:
                    continue
                if any(signal in p["traces"] for p in info["periods"].values()):
                    for region in group_regions(meta, signal):
                        grouped[(signal, name, meta["treatment"], meta["dose_mg_kg"],
                                 region, meta["cell_type"] if signal == "vm" else "")].append(record)
    result = []
    for key, members in sorted(grouped.items()):
        signal, name, treatment, dose, region, cell_type = key
        if signal in {"rate", "lfp"}:
            unique = {}
            for record in members:
                meta = record["metadata"]
                source = (meta["path"], meta["mouse_id"], meta["recording_date"],
                          meta.get("source_recording_id") or meta["session_id"])
                unique.setdefault(source, record)
            members = list(unique.values())
        units = defaultdict(list)
        for record in members:
            meta = record["metadata"]
            unit = group_unit(meta, signal)
            units[unit].append(record)
        summaries = []
        for unit, repeats in sorted(units.items()):
            values, counts, eligible, durations = [], [], [], []
            for period in active_periods:
                items = [_period_entry(r["movement"]["types"][name]["periods"], period) for r in repeats]
                if signal == "rate":
                    included = [p for p in items if np.isfinite(p["rate_hz"]) and p["valid_duration_s"] > 0]
                    count = int(sum(p["count"] for p in included))
                    duration = float(sum(p["valid_duration_s"] for p in included))
                    value = count/duration if count >= minimum and duration > 0 else np.nan
                else:
                    arrays = [np.asarray(p["traces"][signal]["events"], float) for p in items
                              if signal in p["traces"]]
                    count = int(sum(len(array) for array in arrays))
                    duration = np.nan
                    value = (np.mean(np.concatenate(arrays), axis=0) if count >= minimum else
                             np.full_like(repeats[0]["movement"]["trace_time_s"], np.nan))
                values.append(value)
                counts.append(count)
                eligible.append(bool(count >= minimum and (duration > 0 if signal == "rate" else True)))
                durations.append(duration)
            first_meta = repeats[0]["metadata"]
            cell_ids = sorted({str(r["metadata"].get("raw_cell_id")) for r in repeats
                               if r["metadata"].get("raw_cell_id") is not None and str(r["metadata"].get("raw_cell_id")).strip()})
            summary = dict(
                unit=list(unit),
                mouse_id=unit[0],
                recording_date=first_meta.get("recording_date", ""),
                raw_cell_id=(first_meta.get("raw_cell_id") if signal != "rate" else (", ".join(cell_ids) if cell_ids else None)),
                recordings=len(repeats),
                event_counts=counts,
                eligible=eligible,
                valid_durations_s=durations,
            )
            for period, value in zip(active_periods, values):
                summary[period] = value
            if signal == "lfp":
                summary.update(trial_fields(first_meta))
            summaries.append(summary)
        group = dict(signal=signal, movement_type=name, treatment=treatment, dose_mg_kg=dose,
                     region=region, cell_type=cell_type, unit_type=unit_type(signal),
                     units=summaries, mouse_count=len({s["mouse_id"] for s in summaries}),
                     min_events_per_unit_period=minimum,
                     periods=list(active_periods),
                     post_mode=parameters.post_mode,
                     period_parameters=asdict(parameters),
                     period_labels=movement_period_labels(parameters))
        if signal == "rate":
            if active_periods == MOVEMENT_POST_PERIODS:
                period_stats = dict(
                    pre_post=paired_statistics([[u["pre"], u["post"]] for u in summaries]),
                )
                group["period_statistics"] = period_stats
                group["statistics"] = period_stats["pre_post"]
            else:
                period_stats = dict(
                    pre_early=paired_statistics([[u["pre"], u["early"]] for u in summaries]),
                    pre_late=paired_statistics([[u["pre"], u["late"]] for u in summaries]),
                    early_late=paired_statistics([[u["early"], u["late"]] for u in summaries]),
                )
                group["period_statistics"] = period_stats
                group["statistics"] = period_stats["early_late"]
            for unit_summary in summaries:
                unit_summary["paired_eligible"] = bool(
                    np.isfinite([unit_summary[p] for p in active_periods]).all()
                )
            group["included_event_counts"] = [
                sum(u["event_counts"][i] for u in summaries if u["eligible"][i])
                for i in range(len(active_periods))
            ]
            paired = [u for u in summaries if u["paired_eligible"]]
            group["paired_event_counts"] = [
                sum(u["event_counts"][i] for u in paired)
                for i in range(len(active_periods))
            ]
            for period in active_periods:
                vals = np.asarray([u[period] for u in summaries], float)
                finite = np.isfinite(vals)
                n_p = int(finite.sum())
                group[period+"_mean"] = float(np.mean(vals[finite])) if n_p else np.nan
                group[period+"_sem"] = float(np.std(vals[finite], ddof=1)/np.sqrt(n_p)) if n_p > 1 else np.nan
                group[period+"_n"] = n_p
        else:
            group["time_s"] = members[0]["movement"]["trace_time_s"]
            group["included_event_counts"] = [
                sum(u["event_counts"][i] for u in summaries if u["eligible"][i])
                for i in range(len(active_periods))
            ]
            for period in active_periods:
                matrix = np.asarray([u[period] for u in summaries])
                count = np.isfinite(matrix).sum(axis=0)
                mean = mean_finite(matrix)
                sem = np.sqrt(np.divide(np.where(np.isfinite(matrix), (matrix-mean)**2, 0).sum(axis=0),
                                        count*(count-1), out=np.full(len(mean), np.nan), where=count > 1))
                group[period+"_mean"] = mean
                group[period+"_sem"] = sem
                group[period+"_n"] = count
                group[period+"_mice"] = contributing_mice([u["unit"] for u in summaries], np.isfinite(matrix))
        result.append(group)
    return result


def attach_followup_movement_groups(groups, records, minimum, group_exclusions=None):
    """Attach later events to existing biological units without incrementing N."""
    from .infusion_group import mean_finite, paired_statistics
    exclusions = GroupExclusions.from_value(group_exclusions)
    references = {(r["metadata"]["path"], r["metadata"]["raw_cell_id"], r["metadata"]["session_id"]): r["metadata"]
                  for r in records if not r.get("linked_followup")}
    for group in groups:
        signal, name = group["signal"], group["movement_type"]
        active_periods = group_movement_periods(group)
        later_by_unit = defaultdict(list)
        for record in records:
            if not record.get("linked_followup") or not record.get("movement"):
                continue
            meta = record["metadata"]
            if not exclusions.includes(meta, signal) or not matches_group(meta, group):
                continue
            info = record["movement"]["types"][name]
            if info["review"] != "approved":
                continue
            reference = references.get((meta["path"], meta["raw_cell_id"], meta.get("baseline_reference", {}).get("session_id")))
            if signal == "lfp" and reference is None:
                continue
            unit = group_unit(reference if signal == "lfp" else meta, signal)
            if reference is not None and not exclusions.includes(reference, signal):
                continue
            later_by_unit[unit].append(info["periods"]["followup"])
        if not later_by_unit:
            continue
        later_values, later_counts = [], []
        for unit in group["units"]:
            periods = later_by_unit.get(tuple(unit["unit"]), [])
            if signal == "rate":
                usable = [p for p in periods if np.isfinite(p["rate_hz"]) and p["valid_duration_s"] > 0]
                count = sum(p["count"] for p in usable)
                exposure = sum(p["valid_duration_s"] for p in usable)
                value = count/exposure if count >= minimum and exposure > 0 else np.nan
            else:
                arrays = [np.asarray(p["traces"][signal]["events"], float)
                          for p in periods if signal in p["traces"]]
                count = sum(len(a) for a in arrays)
                value = (np.mean(np.concatenate(arrays), axis=0) if count >= minimum else
                         np.full_like(group["time_s"], np.nan))
            unit["followup"] = value
            unit["followup_event_count"] = count
            later_values.append(value)
            later_counts.append(count)
        if signal == "rate":
            values = np.asarray(later_values, float)
            finite = np.isfinite(values)
            n_f = int(finite.sum())
            sem_f = float(np.std(values[finite], ddof=1) / np.sqrt(n_f)) if n_f > 1 else np.nan
            followup_summary = dict(
                mean=float(mean_finite(values)),
                sem=sem_f,
                n=n_f,
                included_events=int(sum(c for c, value in zip(later_counts, values) if np.isfinite(value))),
            )
            if active_periods == MOVEMENT_POST_PERIODS:
                triples = np.asarray([[u.get("pre", np.nan), u.get("post", np.nan), u["followup"]]
                                      for u in group["units"]], float)
                followup_summary["pre_followup"] = paired_statistics(triples[:, [0, 2]])
                followup_summary["post_followup"] = paired_statistics(triples[:, [1, 2]])
            else:
                quads = np.asarray([[u.get("pre", np.nan), u["early"], u["late"], u["followup"]]
                                    for u in group["units"]], float)
                followup_summary["pre_followup"] = paired_statistics(quads[:, [0, 3]])
                followup_summary["early_followup"] = paired_statistics(quads[:, [1, 3]])
                followup_summary["late_followup"] = paired_statistics(quads[:, [2, 3]])
            group["followup"] = followup_summary
        else:
            matrix = np.asarray(later_values, float)
            counts = np.isfinite(matrix).sum(axis=0)
            mean = mean_finite(matrix)
            sem = np.sqrt(np.divide(np.where(np.isfinite(matrix), (matrix-mean)**2, 0).sum(axis=0),
                                    counts*(counts-1), out=np.full(len(mean), np.nan), where=counts > 1))
            group["followup"] = dict(mean=mean, sem=sem, n=counts,
                mouse_count=contributing_mice([u["unit"] for u in group["units"]], np.isfinite(matrix)),
                included_events=int(sum(c for c, value in zip(later_counts, matrix) if np.isfinite(value).any())))


def load_movement_detail(row, parameters, group_parameters, event_time_s, cancel=lambda: False, cache=None):
    """Native, on-demand physiology and camera samples for one detected event."""
    check_source(row)
    session, reference = _load_movement_preview_sessions(row, "movement", cache=cache)
    bounds = (event_time_s-parameters.epoch_pre_s, event_time_s+parameters.epoch_post_s)
    link = session["metadata"].get("baseline_reference", {})
    detection = detect_recording(session, parameters, reference)
    times = detection["time_s"]
    visible = (times >= bounds[0]) & (times <= bounds[1])
    first_infusion = (float(detection["infusion_intervals_s"][0, 0]) if len(detection["infusion_intervals_s"])
                      else -float(link["elapsed_from_infusion_s"]))
    physiology = lfp_preview(session, row, group_parameters,
                             bounds=(bounds[0]-first_infusion, bounds[1]-first_infusion), cancel=cancel)
    return dict(time_s=times[visible]-event_time_s,
                signals={name: values[visible] for name, values in detection["signals"].items()},
                physiology=physiology, event_time_s=event_time_s,
                first_infusion_s=first_infusion,
                bounds_s=(-parameters.epoch_pre_s, parameters.epoch_post_s))

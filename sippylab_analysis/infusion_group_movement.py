"""Reviewed movement onsets on the saved infusion WaveSurfer clock."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np

from .infusion_dataset import get_session, load_dataset
from .infusion_group_traces import check_source, lfp_preview
from .infusion_group_identity import group_unit, unit_type, trial_fields, contributing_mice, lfp_group_records
from .infusion_group_membership import GroupExclusions, group_regions, matches_group
from .infusion_trimming import analysis_view
from .video_storage import check_cancel


MOVEMENT_TYPES = ("whisker", "face")
GROUP_TRACE_HZ = 1000.


@dataclass(frozen=True)
class MovementGroupParameters:
    min_events_per_unit_period: int = 5

    def validate(self):
        if (isinstance(self.min_events_per_unit_period, bool)
                or not isinstance(self.min_events_per_unit_period, int)
                or self.min_events_per_unit_period < 1):
            raise ValueError("Minimum movement events must be a positive integer")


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
        if not -self.epoch_pre_s <= self.epoch_baseline_start_s < self.epoch_baseline_end_s < 0:
            raise ValueError("Epoch baseline must lie inside the pre-event epoch")


def review_signature(row, parameters):
    """Review identity changes when source, masks, or detection criteria change."""
    payload = dict(path=row["path"], size=row["file_size"], mtime=row["file_mtime_ns"],
                   cell=row["raw_cell_id"], session=row["session_id"], criteria=asdict(parameters))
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


def load_movement_review(row, parameters, cancel=lambda: False):
    check_cancel(cancel)
    check_source(row)
    dataset = load_dataset(row["path"])
    session = get_session(dataset, row["raw_cell_id"], row["session_id"])
    link = session["metadata"].get("baseline_reference", {})
    reference = (get_session(dataset, row["raw_cell_id"], link["session_id"])
                 if link.get("role") == "followup" else None)
    result = detect_recording(session, parameters, reference)
    check_cancel(cancel)
    return result


def event_periods(session, group_parameters):
    if session.get("metadata", {}).get("baseline_reference", {}).get("role") == "followup":
        return dict(followup=(group_parameters.followup_start_s, group_parameters.followup_end_s))
    events = session["infusions"]["measured_WS"]
    starts, stops = np.asarray(events["onset_s"], float), np.asarray(events["offset_s"], float)
    return dict(pre=(starts[0]+group_parameters.pre_start_s, starts[0]+group_parameters.pre_end_s),
                post=(stops[-1]+group_parameters.post_start_s, stops[-1]+group_parameters.post_end_s))


def _rate(times, valid, onset_times, bounds, nominal, min_coverage):
    span = float(bounds[1]-bounds[0])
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
    baseline = (relative >= parameters.epoch_baseline_start_s-1e-9) & (relative < parameters.epoch_baseline_end_s-1e-9)
    if not baseline.any():
        return None, "No pre-event baseline samples"
    grid = np.arange(-round(parameters.epoch_pre_s*GROUP_TRACE_HZ),
                     round(parameters.epoch_post_s*GROUP_TRACE_HZ)+1)/GROUP_TRACE_HZ
    return np.interp(grid, relative, segment-np.mean(segment[baseline])), ""


def analyze_movement(session, row, parameters, group_parameters, processed, approvals,
                     cancel=lambda: False, reference_session=None):
    signature = review_signature(row, parameters)
    for name in MOVEMENT_TYPES:
        if approvals.get(name, {}).get("signature") != signature or approvals[name]["status"] not in {"approved", "rejected"}:
            raise ValueError(f"Movement QC pending for {row['session_id']} / {name}")
    detection = detect_recording(session, parameters, reference_session)
    first_infusion = (float(detection["infusion_intervals_s"][0, 0])
                      if len(detection["infusion_intervals_s"]) else
                      -float(session["metadata"]["baseline_reference"]["elapsed_from_infusion_s"]))
    times, nominal = detection["time_s"], detection["nominal_s"]
    metrics = analysis_view(session)["video_metrics"]
    frame_ids = np.asarray(metrics["frame_index"]) if "frame_index" in metrics else np.arange(len(times))
    bounds = event_periods(session, group_parameters)
    fs = float(session["wavesurfer"]["sampling_rate_hz"])
    events, types = [], {}
    for name in MOVEMENT_TYPES:
        check_cancel(cancel)
        if approvals[name]["status"] == "rejected":
            types[name] = dict(review="rejected", candidate_count=len(detection["onsets"][name]), periods={})
            continue
        indices = detection["onsets"][name]
        onset_times = times[indices]
        valid = np.isfinite(detection["signals"][name])
        periods = {period: dict(_rate(times, valid, onset_times, span, nominal, group_parameters.min_coverage), traces={})
                   for period, span in bounds.items()}
        collected = {period: defaultdict(list) for period in bounds}
        for index in indices:
            when = float(times[index])
            period = next((key for key, span in bounds.items() if span[0] <= when < span[1]), "infusion_or_other")
            event = dict(type=name, frame_index=int(frame_ids[index]), ws_time_s=when,
                         relative_to_first_infusion_s=when-first_infusion,
                         period=period, signal_status={}, epoch_index={})
            if period in bounds:
                for signal, values in processed.items():
                    trace, reason = _epoch(values, fs, when, bounds[period], parameters)
                    event["signal_status"][signal] = reason or "included"
                    if trace is not None:
                        event["epoch_index"][signal] = len(collected[period][signal])
                        collected[period][signal].append(trace)
            events.append(event)
        for period in bounds:
            for signal, traces in collected[period].items():
                periods[period]["traces"][signal] = dict(
                    count=len(traces), mean=np.mean(traces, axis=0),
                    # Kept per event so export can include each approved aligned epoch.
                    events=np.asarray(traces))
        duration = group_parameters.movement_interval_s
        first = int(np.floor((times[0]-first_infusion)/duration))
        last = int(np.ceil((times[-1]+nominal/2-first_infusion)/duration))
        starts = np.arange(first, last)*duration
        rates = [_rate(times, valid, onset_times, (start+first_infusion, start+duration+first_infusion),
                       nominal, group_parameters.min_coverage) for start in starts]
        bins = dict(start_s=starts, end_s=starts+duration, time_s=starts+duration/2, interval_s=duration)
        for field in ("count", "valid_duration_s", "coverage", "rate_hz", "reason"):
            bins[field] = [item[field] for item in rates]
        types[name] = dict(review="approved", candidate_count=len(indices), periods=periods, bins=bins)
    return dict(types=types, events=events, approvals=approvals,
                trace_time_s=np.arange(-round(parameters.epoch_pre_s*GROUP_TRACE_HZ),
                                       round(parameters.epoch_post_s*GROUP_TRACE_HZ)+1)/GROUP_TRACE_HZ,
                group_trace_hz=GROUP_TRACE_HZ)


def build_movement_bin_groups(records, group_exclusions=None):
    """Counts/exposure within each mouse, then equal mouse means per interval."""
    from .infusion_group import mean_finite
    exclusions = GroupExclusions.from_value(group_exclusions)
    grouped = defaultdict(list)
    seen = set()
    for record in records:
        meta = record["metadata"]
        if not exclusions.includes(meta, "rate"):
            continue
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


def build_movement_groups(records, parameters=None, group_exclusions=None):
    """Pool events within Vm cells/LFP trials and exposure within mice."""
    from .infusion_group import mean_finite, paired_statistics
    parameters = parameters or MovementGroupParameters()
    parameters.validate()
    minimum = parameters.min_events_per_unit_period
    exclusions = GroupExclusions.from_value(group_exclusions)
    grouped = defaultdict(list)
    lfp_members = {id(r) for r in lfp_group_records(records, exclusions)}
    for record in records:
        movement = record.get("movement")
        if not movement:
            continue
        meta = record["metadata"]
        if not exclusions.includes(meta, "rate"):
            continue
        for name, info in movement["types"].items():
            if info["review"] != "approved":
                continue
            grouped[("rate", name, meta["treatment"], meta["dose_mg_kg"], "", "")].append(record)
            for signal in ("vm", "lfp"):
                if not exclusions.includes(meta, signal):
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
            pair, counts, eligible, durations = [], [], [], []
            for period in ("pre", "post"):
                items = [r["movement"]["types"][name]["periods"][period] for r in repeats]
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
                pair.append(value)
                counts.append(count)
                eligible.append(bool(count >= minimum and (duration > 0 if signal == "rate" else True)))
                durations.append(duration)
            summaries.append(dict(unit=list(unit), mouse_id=unit[0], recordings=len(repeats),
                                  event_counts=counts, eligible=eligible, valid_durations_s=durations,
                                  pre=pair[0], post=pair[1]))
        if signal == "lfp":
            for item, (_, repeats) in zip(summaries, sorted(units.items())):
                item.update(trial_fields(repeats[0]["metadata"]))
        group = dict(signal=signal, movement_type=name, treatment=treatment, dose_mg_kg=dose,
                     region=region, cell_type=cell_type, unit_type=unit_type(signal),
                     units=summaries, mouse_count=len({s["mouse_id"] for s in summaries}),
                     min_events_per_unit_period=minimum)
        if signal == "rate":
            group["statistics"] = paired_statistics([[u["pre"], u["post"]] for u in summaries])
            for unit_summary in summaries:
                unit_summary["paired_eligible"] = bool(np.isfinite([unit_summary["pre"], unit_summary["post"]]).all())
            paired = [u for u in summaries if u["paired_eligible"]]
            group["included_event_counts"] = [sum(u["event_counts"][i] for u in paired) for i in (0, 1)]
        else:
            group["time_s"] = members[0]["movement"]["trace_time_s"]
            group["included_event_counts"] = [sum(u["event_counts"][i] for u in summaries if u["eligible"][i])
                                              for i in (0, 1)]
            for period in ("pre", "post"):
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
            triples = np.asarray([[u["pre"], u["post"], u["followup"]] for u in group["units"]], float)
            group["followup"] = dict(mean=float(mean_finite(values)), n=int(np.isfinite(values).sum()),
                included_events=int(sum(c for c, value in zip(later_counts, values) if np.isfinite(value))),
                pre_followup=paired_statistics(triples[:, [0, 2]]))
        else:
            matrix = np.asarray(later_values, float)
            counts = np.isfinite(matrix).sum(axis=0)
            mean = mean_finite(matrix)
            sem = np.sqrt(np.divide(np.where(np.isfinite(matrix), (matrix-mean)**2, 0).sum(axis=0),
                                    counts*(counts-1), out=np.full(len(mean), np.nan), where=counts > 1))
            group["followup"] = dict(mean=mean, sem=sem, n=counts,
                mouse_count=contributing_mice([u["unit"] for u in group["units"]], np.isfinite(matrix)),
                included_events=int(sum(c for c, value in zip(later_counts, matrix) if np.isfinite(value).any())))


def load_movement_detail(row, parameters, group_parameters, event_time_s, cancel=lambda: False):
    """Native, on-demand physiology and camera samples for one detected event."""
    check_source(row)
    dataset = load_dataset(row["path"])
    session = get_session(dataset, row["raw_cell_id"], row["session_id"])
    bounds = (event_time_s-parameters.epoch_pre_s, event_time_s+parameters.epoch_post_s)
    link = session["metadata"].get("baseline_reference", {})
    reference = (get_session(dataset, row["raw_cell_id"], link["session_id"])
                 if link.get("role") == "followup" else None)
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

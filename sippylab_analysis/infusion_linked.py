"""Explicit same-cell reference sessions for pulse-free infusion follow-ups."""
from datetime import datetime, timedelta
from copy import deepcopy

import numpy as np

from .infusion_trimming import analysis_view


REFERENCE_WINDOW_S = (-60., 0.)


def session_start(session):
    """WaveSurfer sweep start as a naive wall-clock datetime, when recorded."""
    clock = np.asarray(session["metadata"].get("ws_clock_at_run_start", []), float).ravel()
    stamp = float(session["wavesurfer"].get("acquisition_timestamp", np.nan))
    if len(clock) != 6 or not np.isfinite(clock).all() or not np.isfinite(stamp):
        return None
    try:
        return datetime(*(int(v) for v in clock[:5])) + timedelta(seconds=float(clock[5]) + stamp)
    except (ValueError, OverflowError):
        return None


def reference_baselines(session, window_s=REFERENCE_WINDOW_S):
    """Finite, QC-retained native values immediately before measured DO2."""
    onsets = np.asarray(session["infusions"]["measured_WS"]["onset_s"], float)
    if not len(onsets):
        raise ValueError("Reference recording must contain a measured syringe pulse")
    onset = float(onsets[0])
    if not window_s[0] < window_s[1] <= 0:
        raise ValueError("Reference window must end at or before the first infusion")
    view = analysis_view(session)
    result = {}
    for name in ("pupil", "whisker", "face", "piezo"):
        data = view["piezo_samples"] if name == "piezo" else view["video_metrics"]
        values = np.asarray(data["voltage_v" if name == "piezo" else name + "_px"], float)
        times = np.asarray(data["ws_time_s"], float)
        included = np.asarray(data["in_ws_coverage"], bool)
        mask = (included & np.isfinite(values) & (times >= onset + window_s[0])
                & (times < onset + window_s[1]))
        selected = values[mask]
        mean = float(np.mean(selected)) if len(selected) else None
        std = float(np.std(selected, ddof=0)) if len(selected) else None
        reason = ("Fewer than two valid reference samples" if len(selected) < 2 else
                  "Zero reference variability" if std == 0 else None)
        result[name] = dict(n=int(len(selected)), mean=mean, std=std, ddof=0,
                            onset_s=onset, window_s=list(window_s), available=reason is None,
                            reason=reason)
    return result


def _normalize_frame(frame, statistics, include=None):
    for name in ("pupil", "whisker", "face", "piezo"):
        if name == "piezo" and "voltage_v" not in frame:
            continue
        if name != "piezo" and name + "_px" not in frame:
            continue
        stat = statistics[name]
        values = np.asarray(frame["voltage_v" if name == "piezo" else name + "_px"], float)
        z = np.full(len(values), np.nan)
        if stat["available"]:
            z = (values - stat["mean"]) / stat["std"]
        valid = np.asarray(frame["in_ws_coverage"], bool)
        if include is not None:
            valid &= np.asarray(include[name], bool)
        z[~valid] = np.nan
        frame[name + "_z"] = z


def apply_shared_baseline(session, statistics):
    """Keep native values intact; update stored and exclusion-aware z columns."""
    camera = session["video"]["cam0"]
    metrics, piezo = camera["metrics"], session["piezo"]["samples"]
    _normalize_frame(metrics, statistics)
    _normalize_frame(piezo, statistics)
    camera["baseline_statistics"] = {name: dict(statistics[name]) for name in ("pupil", "whisker", "face")}
    session["piezo"]["baseline_statistics"] = dict(statistics["piezo"])
    if "analysis_data" in session:
        view = session["analysis_data"]
        _normalize_frame(view["video_metrics"], statistics, view["included_masks"])
        _normalize_frame(view["piezo_samples"], statistics, view["included_masks"])
        view["baseline_statistics"] = {name: dict(value) for name, value in statistics.items()}
        view["warnings"] = [w for w in view.get("warnings", []) if not any(w.startswith(n + ":") for n in statistics)]
        view["warnings"].extend(f"{name}: {stat['reason']}; z-scores unavailable"
                                for name, stat in statistics.items() if not stat["available"])


def link_followup(dataset, cell_id, reference_id, followup_id, offset_s=None):
    """Link two accepted sessions of one neuron; never fabricate a DO2 pulse."""
    cell = dataset["cells"][str(cell_id)]
    sessions = cell["sessions"]
    if reference_id == followup_id or reference_id not in sessions or followup_id not in sessions:
        raise ValueError("Choose two distinct accepted sessions under the same raw cell")
    reference, followup = sessions[reference_id], sessions[followup_id]
    if not len(reference["infusions"]["measured_WS"]["onset_s"]):
        raise ValueError("Reference session has no measured syringe pulse")
    if len(followup["infusions"]["measured_WS"]["onset_s"]):
        raise ValueError("Follow-up session must have no measured syringe pulse")
    for field in ("treatment", "dose_mg_kg", "recording_date"):
        if str(reference["metadata"].get(field)) != str(followup["metadata"].get(field)):
            raise ValueError(f"Linked sessions disagree on {field}")
    first = float(reference["infusions"]["measured_WS"]["onset_s"][0])
    origin, later = session_start(reference), session_start(followup)
    source = "recorded_wavesurfer_clock"
    if offset_s is None:
        if origin is None or later is None:
            raise ValueError("WaveSurfer run clocks are missing; enter the follow-up offset explicitly")
        offset_s = (later - origin).total_seconds() - first
    else:
        source = "user_entered_offset"
    if not np.isfinite(offset_s) or offset_s <= -first:
        raise ValueError("Follow-up must start after the reference recording")
    stats = reference_baselines(reference)
    apply_shared_baseline(reference, stats)
    apply_shared_baseline(followup, stats)
    reference["metadata"]["baseline_reference"] = dict(role="reference", session_id=reference_id,
        window_s=list(REFERENCE_WINDOW_S))
    followup["metadata"]["baseline_reference"] = dict(role="followup", session_id=reference_id,
        window_s=list(REFERENCE_WINDOW_S), elapsed_from_infusion_s=float(offset_s), offset_source=source)
    dataset["metadata"]["schema_version"] = "infusion_intermediate_v4"
    return stats


def import_followup(dataset, source_dataset, cell_id, followup_id):
    """Copy an accepted no-pulse sweep from another revision of the same mouse/cell."""
    cell_id = str(cell_id)
    if dataset["metadata"]["mouse_information"]["mouse_id"] != source_dataset["metadata"]["mouse_information"]["mouse_id"]:
        raise ValueError("Saved files belong to different mice")
    if cell_id not in dataset["cells"] or cell_id not in source_dataset["cells"]:
        raise ValueError("Raw cell ID is missing from one saved file")
    target, source = dataset["cells"][cell_id], source_dataset["cells"][cell_id]
    for field in ("cell_type", "brain_regions"):
        if target["metadata"].get(field) != source["metadata"].get(field):
            raise ValueError(f"Saved cell {cell_id} differs in {field}")
    if followup_id in target["sessions"]:
        raise ValueError("Follow-up session already exists in the reference file")
    if followup_id not in source["sessions"]:
        raise ValueError("Follow-up session was not found in the selected file")
    followup = source["sessions"][followup_id]
    if len(followup["infusions"]["measured_WS"]["onset_s"]):
        raise ValueError("Imported follow-up must have no measured syringe pulse")
    if followup["alignment"]["QC_status"] != "accepted":
        raise ValueError("Imported follow-up QC has not been accepted")
    target["sessions"][followup_id] = deepcopy(followup)

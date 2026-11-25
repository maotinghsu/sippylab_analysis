"""Reversible exclusions on the WaveSurfer clock, ONLY for infusion sessions.

Raw arrays, clocks, frames, events, and intrinsic properties are never edited.
Consumers must use ``analysis_view`` for analysis-ready values. Excluded values
are NaN on their original time axis; time is never compressed or interpolated.
"""
from copy import deepcopy
from datetime import datetime, timezone

import numpy as np

from .video_session import baseline_z
from .infusion_signals import (available_signals, ephys_fields, fp_channels,
                               has_piezo, has_video, recording_mode, waveform_sample_count)

SCOPE_LABELS = {
    "vm": "Vm only",
    "lfp": "LFP only",
    "vm_lfp": "Vm + LFP",
    "fp_red": "FP Red only",
    "fp_green": "FP Green only",
    "fp": "All FP channels",
    "all": "All aligned signals",
}
SCOPE_SIGNALS = {
    "vm": ("vm",),
    "lfp": ("lfp",),
    "vm_lfp": ("vm", "lfp"),
    "fp_red": ("fp_red",),
    "fp_green": ("fp_green",),
    "fp": ("fp_red", "fp_green"),
    "all": ("vm", "lfp", "fp_red", "fp_green", "pupil", "whisker", "face", "piezo"),
}
SIGNALS = SCOPE_SIGNALS["all"]


def recording_duration(session):
    ws = session["wavesurfer"]
    return waveform_sample_count(ws, recording_mode(session)) / float(ws["sampling_rate_hz"])


def available_scopes(session):
    sigs = set(available_signals(session))
    out = {}
    if "vm" in sigs:
        out["vm"] = SCOPE_LABELS["vm"]
    if "lfp" in sigs:
        out["lfp"] = SCOPE_LABELS["lfp"]
    if "vm" in sigs and "lfp" in sigs:
        out["vm_lfp"] = SCOPE_LABELS["vm_lfp"]
    if "fp_red" in sigs:
        out["fp_red"] = SCOPE_LABELS["fp_red"]
    if "fp_green" in sigs:
        out["fp_green"] = SCOPE_LABELS["fp_green"]
    if "fp_red" in sigs and "fp_green" in sigs:
        out["fp"] = SCOPE_LABELS["fp"]
    out["all"] = SCOPE_LABELS["all"]
    return out


def validate_intervals(intervals, duration_s):
    """Return clean, ordered records; each interval is half-open [start, end)."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("WaveSurfer recording duration must be positive")
    clean = []
    for index, interval in enumerate(intervals, 1):
        try:
            start, end = float(interval["start_s"]), float(interval["end_s"])
            scope, reason = str(interval["scope"]), str(interval["reason"]).strip()
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Interval {index}: enter numeric start/end, a scope, and a reason") from error
        if not np.isfinite([start, end]).all() or not 0 <= start < end <= duration_s:
            raise ValueError(f"Interval {index}: require 0 <= start < end <= {duration_s:.9g} WS seconds")
        if scope not in SCOPE_SIGNALS:
            raise ValueError(f"Interval {index}: unknown signal scope {scope!r}")
        if not reason:
            raise ValueError(f"Interval {index}: an exclusion reason is required")
        clean.append(dict(start_s=start, end_s=end, scope=scope, reason=reason))
    return clean


def merged_ranges(intervals, signal):
    """Union overlaps independently for each signal; retain reasons in records."""
    ranges = sorted((row["start_s"], row["end_s"]) for row in intervals
                    if signal in SCOPE_SIGNALS[row["scope"]])
    merged = []
    for start, end in ranges:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def native_inclusion_mask(times, ranges, displacement=False):
    """Keep native samples except excluded points and gap-crossing movements.

    A displacement belongs to the segment from the previous frame to this one.
    Even a bad interval strictly BETWEEN those two frames invalidates it.
    An interval ending exactly at the previous frame does not invalidate the
    next displacement (half-open semantics).
    """
    times = np.asarray(times, dtype=float)
    included = np.isfinite(times)
    for start, end in ranges:
        included &= ~((times >= start) & (times < end))
        if displacement:
            crosses = (times[:-1] < end) & (times[1:] >= start)
            included[1:] &= ~crosses
    return included


def plot_connections(times, values, ranges):
    """Break display lines across exclusions even when no sample lies inside.

    This affects rendering only; retained pupil/voltage samples stay unchanged.
    pyqtgraph connect[i] controls the line from sample i to sample i+1.
    """
    times, values = np.asarray(times), np.asarray(values)
    connections = np.zeros(len(times), dtype=bool)
    valid = np.isfinite(times) & np.isfinite(values)
    connections[:-1] = valid[:-1] & valid[1:]
    for start, end in ranges:
        connections[:-1] &= ~((times[:-1] < end) & (times[1:] >= start))
    return connections


def analysis_view(session):
    """One access point for downstream analysis, including untrimmed v1 data."""
    if "analysis_data" in session:
        if "qc_exclusions" not in session:
            raise ValueError("Masked analysis data is missing its exclusion provenance")
        return session["analysis_data"]
    if "qc_exclusions" in session:
        raise ValueError("Exclusion records are present but analysis-ready data is missing")
    video = has_video(session)
    piezo = has_piezo(session)
    camera = session["video"]["cam0"] if video else None
    baselines = dict(camera["baseline_statistics"]) if camera is not None else {}
    if piezo:
        baselines["piezo"] = session["piezo"]["baseline_statistics"]
    out = dict(
        wavesurfer=session["wavesurfer"],
        video_metrics=camera["metrics"] if camera is not None else None,
        piezo_samples=session["piezo"]["samples"] if piezo else None,
        baseline_statistics=baselines,
    )
    if "fiber_photometry" in session:
        out["fiber_photometry"] = session["fiber_photometry"]
    return out


def calculate_exclusions(session, intervals):
    """Build analysis-ready copies from ORIGINAL values, never prior masks.

    Baseline normalization uses the FIRST measured WS DO2, even if that pulse
    lies in an excluded interval. For affected signals baseline_z computes:
        z_scores = (pixel_values - baseline_mean) / baseline_std
    where mean and population SD (ddof=0) use remaining finite pre-infusion
    samples. Missing/constant baselines yield NaN, not a later baseline anchor.
    """
    duration = recording_duration(session)
    intervals = validate_intervals(intervals, duration)
    scopes = available_scopes(session)
    for row in intervals:
        if row["scope"] not in scopes:
            raise ValueError(f"Exclusion scope {row['scope']!r} is not applicable to this recording")
    video = has_video(session)
    piezo_ok = has_piezo(session)
    camera = session["video"]["cam0"] if video else None
    ws = session["wavesurfer"]
    n_samples = waveform_sample_count(ws, recording_mode(session))
    ws_times = np.arange(n_samples, dtype=float) / float(ws["sampling_rate_hz"])
    metrics = camera["metrics"].copy() if camera is not None else None
    piezo = session["piezo"]["samples"].copy() if piezo_ok else None
    baselines = deepcopy(dict(camera["baseline_statistics"])) if camera is not None else {}
    if piezo_ok:
        baselines["piezo"] = deepcopy(session["piezo"]["baseline_statistics"])
    measured_onsets = session["infusions"]["measured_WS"]["onset_s"]
    onset = float(measured_onsets[0]) if len(measured_onsets) else None
    linked = session.get("metadata", {}).get("baseline_reference", {})
    fp_out = deepcopy(session["fiber_photometry"]) if "fiber_photometry" in session else None
    result = dict(
        wavesurfer={},
        video_metrics=metrics,
        piezo_samples=piezo,
        baseline_statistics=baselines,
        included_masks={},
        sample_counts={},
        warnings=[],
    )
    if fp_out is not None:
        result["fiber_photometry"] = fp_out

    for signal in available_signals(session):
        if signal in ("vm", "lfp"):
            field = "vm_mV" if signal == "vm" else "lfp_uV"
            times, original = ws_times, np.asarray(ws[field], dtype=float)
            coverage = np.ones(len(times), dtype=bool)
        elif signal in ("fp_red", "fp_green"):
            color = "red" if signal == "fp_red" else "green"
            ch_data = session["fiber_photometry"]["channels"][color]
            times = np.asarray(ch_data["time_s"], dtype=float)
            original = np.asarray(ch_data["envelope"], dtype=float)
            coverage = np.ones(len(times), dtype=bool)
        else:
            data = piezo if signal == "piezo" else metrics
            field = "voltage_v" if signal == "piezo" else signal + "_px"
            times, original = data.ws_time_s.to_numpy(), data[field].to_numpy(dtype=float)
            coverage = data.in_ws_coverage.to_numpy(dtype=bool) & (times >= 0) & (times < duration)
        ranges = merged_ranges(intervals, signal)
        user_included = native_inclusion_mask(times, ranges, displacement=signal in ("face", "whisker"))
        included = coverage & user_included
        values = np.where(included, original, np.nan)
        result["included_masks"][signal] = included
        counts = dict(total=len(values), included=int(included.sum()),
                      user_excluded=int((coverage & ~user_included).sum()),
                      outside_ws=int((~coverage).sum()), finite_usable=int(np.isfinite(values).sum()))
        result["sample_counts"][signal] = counts
        if counts["finite_usable"] == 0:
            result["warnings"].append(f"{signal}: no finite usable samples remain")
        if signal in ("vm", "lfp"):
            result["wavesurfer"][field] = values
        elif signal in ("fp_red", "fp_green"):
            color = "red" if signal == "fp_red" else "green"
            fp_out["channels"][color]["envelope"] = values
        else:
            data[field] = values
            # Ephys-only changes must leave behavior/piezo normalization unchanged.
            if ranges:
                if linked.get("role") == "followup":
                    stat = baselines[signal]
                    data[signal + "_z"] = ((values - stat["mean"]) / stat["std"]
                        if stat["available"] else np.full(len(values), np.nan))
                elif linked.get("role") == "reference":
                    start, end = linked["window_s"]
                    selected = values[(times >= onset + start) & (times < onset + end) & np.isfinite(values)]
                    mean = float(np.mean(selected)) if len(selected) else None
                    std = float(np.std(selected, ddof=0)) if len(selected) else None
                    reason = ("Fewer than two valid reference samples" if len(selected) < 2 else
                              "Zero reference variability" if std == 0 else None)
                    baselines[signal] = dict(n=len(selected), mean=mean, std=std, ddof=0,
                        onset_s=onset, window_s=list(linked["window_s"]), available=reason is None, reason=reason)
                    data[signal + "_z"] = ((values - mean) / std if reason is None
                        else np.full(len(values), np.nan))
                else:
                    data[signal + "_z"], baselines[signal] = baseline_z(values, times, onset)
            else:
                data[signal + "_z"] = np.where(included, data[signal + "_z"], np.nan)
            if not baselines[signal]["available"]:
                result["warnings"].append(f"{signal}: {baselines[signal]['reason']}; z-scores unavailable")
    return intervals, result


def apply_exclusions(session, intervals, reviewed=False):
    """Replace ONLY derived analysis/provenance after successful calculation."""
    intervals, analysis = calculate_exclusions(session, intervals)
    previous_revision = session.get("qc_exclusions", {}).get("revision", 0)
    session["analysis_data"] = analysis
    session["qc_exclusions"] = dict(intervals=intervals, clock="WaveSurfer seconds",
        bounds="half-open [start_s, end_s)", duration_s=recording_duration(session),
        review_status="accepted" if reviewed else "applied_needs_review",
        revision=int(previous_revision) + 1, applied_utc=datetime.now(timezone.utc).isoformat())
    session.pop("qc_exclusion_draft", None)
    return analysis


def remember_exclusions(draft):
    """Retain both applied intervals and un-applied table edits before rebuild."""
    if "aligned_session" not in draft:
        return
    session = draft["aligned_session"]
    for key in ("qc_exclusions", "qc_exclusion_draft"):
        if key in session:
            draft[key] = deepcopy(session[key])
        else:
            draft.pop(key, None)


def restore_exclusions(session, draft):
    """Reapply WS intervals to new tracking; new QC must still be accepted."""
    if "qc_exclusions" in draft:
        apply_exclusions(session, draft["qc_exclusions"]["intervals"])
    if "qc_exclusion_draft" in draft:
        session["qc_exclusion_draft"] = deepcopy(draft["qc_exclusion_draft"])
    return session


def validate_exclusions(session):
    """Check publication integrity; no reader may silently ignore exclusions."""
    if "qc_exclusion_draft" in session:
        raise ValueError("Apply and review the exclusion draft before saving")
    if "qc_exclusions" not in session:
        if "analysis_data" in session:
            raise ValueError("Analysis data has no exclusion provenance")
        return
    review = session["qc_exclusions"]
    if review["review_status"] != "accepted":
        raise ValueError("Review and accept the applied exclusions before saving")
    if (review["duration_s"] != recording_duration(session) or review["clock"] != "WaveSurfer seconds"
            or review["bounds"] != "half-open [start_s, end_s)"):
        raise ValueError("Exclusion clock/bounds do not match this WaveSurfer recording")
    _, expected = calculate_exclusions(session, review["intervals"])
    actual = analysis_view(session)
    if set(actual["included_masks"]) != set(expected["included_masks"]):
        raise ValueError("Saved masks differ from acquired signal availability")
    if set(actual["wavesurfer"]) != set(expected["wavesurfer"]):
        raise ValueError("Saved analysis contains unexpected or missing ephys signals")
    for signal in available_signals(session):
        mask = np.asarray(actual["included_masks"][signal])
        if mask.dtype != np.dtype(bool) or not np.array_equal(mask, expected["included_masks"][signal]):
            raise ValueError(f"{signal}: saved mask does not match exclusion intervals")
    for field in ephys_fields(session).values():
        if not np.array_equal(actual["wavesurfer"][field], expected["wavesurfer"][field], equal_nan=True):
            raise ValueError(f"{field}: analysis values do not match the reviewed exclusions")
    for fp_sig in fp_channels(session):
        color = "red" if fp_sig == "fp_red" else "green"
        actual_env = actual.get("fiber_photometry", {}).get("channels", {}).get(color, {}).get("envelope")
        expected_env = expected.get("fiber_photometry", {}).get("channels", {}).get(color, {}).get("envelope")
        if actual_env is None or not np.array_equal(actual_env, expected_env, equal_nan=True):
            raise ValueError(f"{fp_sig}: analysis values do not match the reviewed exclusions")
    for group in ("video_metrics", "piezo_samples"):
        if expected[group] is None:
            if actual[group] is not None:
                raise ValueError(f"{group}: unexpected data in no-{group.split('_')[0]} session")
        elif actual[group] is None or not actual[group].equals(expected[group]):
            raise ValueError(f"{group}: analysis values or native clocks differ from reviewed exclusions")
    for group in ("baseline_statistics", "sample_counts", "warnings"):
        if actual[group] != expected[group]:
            raise ValueError(f"{group}: metadata differs from reviewed exclusion analysis")

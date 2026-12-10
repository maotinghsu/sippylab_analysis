"""Gap-aware LFP filtering and read-only, on-demand trace previews.

Numerical analysis and trace previews both use every native sample. Selecting a
display range never changes filtering or the underlying numerical analysis.
"""
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .infusion_dataset import load_dataset, load_sessions_slice, get_session, session_ramp
from .infusion_group_cache import session_revision_key
from .infusion_trimming import analysis_view
from .video_storage import check_cancel

_DEFAULT_LOAD_DATASET = load_dataset


def _load_trace_session(row, sections, cache=None):
    if load_dataset is not _DEFAULT_LOAD_DATASET:
        dataset = load_dataset(row["path"])
        return get_session(dataset, row["raw_cell_id"], row["session_id"])
    rev_key = session_revision_key(row)
    cache_key = ("slice", sections, rev_key)

    def _load():
        dataset = load_sessions_slice(row["path"], [(row["raw_cell_id"], row["session_id"])], sections=sections)
        return get_session(dataset, row["raw_cell_id"], row["session_id"])

    if cache is not None:
        return cache.get_or_compute(cache.sessions, cache_key, _load)
    return _load()


def finite_runs(values):
    edges = np.diff(np.r_[False, np.isfinite(values), False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))


def check_source(row):
    """Do not silently preview a changed revision after its analysis was saved."""
    stamp = Path(row["path"]).stat()
    if stamp.st_size != row["file_size"] or stamp.st_mtime_ns != row["file_mtime_ns"]:
        raise ValueError(f"Dataset changed since selection; reload it: {row['path']}")


def filter_lfp(values, fs, parameters, cancel=lambda: False):
    """Fourth-order SOS Butterworth, zero phase, separately within each valid run.

    The explicit three-low-frequency-cycle edge guard is a conservative analysis
    policy, not a claim that all filter transients have a universal duration.
    Returned values include NaN edge guards and are the exact analysis input.
    """
    parameters.validate()
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("LFP sampling rate must be positive and finite")
    values = np.asarray(values, float)
    info = dict(enabled=parameters.lfp_filter_enabled, low_hz=parameters.lfp_low_hz,
                high_hz=parameters.lfp_high_hz, order=4, method="Butterworth SOS forward/backward (zero phase)",
                edge_guard_s=0., edge_intervals_s=[], short_segments=[], valid_samples_before=int(np.isfinite(values).sum()))
    if not parameters.lfp_filter_enabled:
        info.update(valid_samples_after=info["valid_samples_before"], method="Disabled; unfiltered LFP")
        return values.copy(), info
    if parameters.lfp_high_hz >= fs/2:
        raise ValueError(f"LFP high cutoff {parameters.lfp_high_hz:g} Hz must be below Nyquist ({fs/2:g} Hz)")
    sos = butter(4, [parameters.lfp_low_hz, parameters.lfp_high_hz], btype="bandpass", fs=fs, output="sos")
    # Explicitly match SciPy's SOS pad length, so short-run handling is auditable.
    padlen = 3*(2*len(sos)+1-min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    guard = int(np.ceil(3*fs/parameters.lfp_low_hz))
    info["edge_guard_s"] = guard/fs
    filtered = np.full(values.shape, np.nan)
    for start, stop in finite_runs(values):
        check_cancel(cancel)
        if stop-start <= max(padlen, 2*guard):
            info["short_segments"].append([start/fs, stop/fs])
            info["edge_intervals_s"].append([start/fs, stop/fs])
            continue
        segment = sosfiltfilt(sos, values[start:stop], padlen=padlen)
        if not np.isfinite(segment).all():
            raise ValueError(f"Nonfinite filtered LFP in segment {start/fs:g}..{stop/fs:g} s")
        filtered[start+guard:stop-guard] = segment[guard:-guard]
        info["edge_intervals_s"].extend([[start/fs, (start+guard)/fs], [(stop-guard)/fs, stop/fs]])
    info["valid_samples_after"] = int(np.isfinite(filtered).sum())
    return filtered, info


def sample_ceiling(seconds, fs):
    """Half-open sample bounds without a one-sample floating-point boundary error."""
    scaled = float(seconds)*fs
    nearest = np.rint(scaled)
    return int(nearest if abs(scaled-nearest) <= 1e-6 else np.ceil(scaled))


def preview_line(values, fs, onset, bounds=None, max_bins=None, cancel=lambda: False):
    """Every native sample in the half-open range, retaining original NaN gaps.

    The obsolete max_bins argument is accepted for older callers but ignored.
    """
    check_cancel(cancel)
    low, high = (0, len(values)) if bounds is None else (
        max(0, sample_ceiling(bounds[0]+onset, fs)), min(len(values), sample_ceiling(bounds[1]+onset, fs)))
    if high <= low:
        return dict(time_s=np.array([]), values=np.array([]))
    line = dict(time_s=np.arange(low, high, dtype=float)/fs-onset, values=np.array(values[low:high], copy=True))
    check_cancel(cancel)
    return line


def lfp_preview(session, row, parameters, bounds=None, cancel=lambda: False):
    """Build Vm/LFP previews; retain legacy LFP keys for diagnostic callers."""
    ws = analysis_view(session)["wavesurfer"]
    fs = float(session["wavesurfer"]["sampling_rate_hz"])
    events = session["infusions"]["measured_WS"]
    starts, stops = np.asarray(events["onset_s"], float), np.asarray(events["offset_s"], float)
    onset = (float(starts[0]) if len(starts) else
             -float(session.get("metadata", {}).get("baseline_reference", {}).get("elapsed_from_infusion_s", 0)))
    result = dict(metadata=dict(row), time_label=preview_time_label(session), signals={}, infusion_intervals_s=np.column_stack([starts-onset, stops-onset]))
    duration = 0.
    for signal, field in (("vm", "vm_mV"), ("lfp", "lfp_uV")):
        if field not in ws:
            continue
        raw = np.asarray(ws[field], float)
        duration = max(duration, len(raw)/fs)
        gaps = [[a/fs-onset, b/fs-onset] for a, b in finite_runs(np.where(np.isfinite(raw), np.nan, 0.))]
        if signal == "vm":
            result["signals"][signal] = dict(line=preview_line(raw, fs, onset, bounds, cancel=cancel),
                gaps_s=gaps, edge_intervals_s=[], label="Recorded Vm (APs retained)", units="mV")
        else:
            filtered, info = filter_lfp(raw, fs, parameters, cancel)
            edges = np.asarray(info["edge_intervals_s"]).reshape(-1, 2)-onset
            result.update(raw=preview_line(raw, fs, onset, bounds, cancel=cancel),
                filtered=preview_line(filtered, fs, onset, bounds, cancel=cancel), filter=info,
                gaps_s=gaps, edge_intervals_s=edges)
            result["signals"][signal] = dict(line=result["filtered"], gaps_s=gaps, edge_intervals_s=edges,
                label="Filtered LFP" if info["enabled"] else "LFP (filter disabled)", units="µV")
    if not result["signals"]:
        raise ValueError("No saved Vm or LFP trace available")
    result["bounds_s"] = list(bounds) if bounds is not None else [-onset, duration-onset]
    return result


def load_lfp_preview(row, parameters, bounds=None, cancel=lambda: False, cache=None):
    """Load one source on demand; never retain native traces across recordings."""
    check_cancel(cancel)
    check_source(row)
    session = _load_trace_session(row, "trace_preview", cache=cache)
    preview = lfp_preview(session, row, parameters, bounds, cancel)
    check_cancel(cancel)
    check_source(row)
    return preview


def ap_preview(session, row, bounds=None, cancel=lambda: False):
    from .infusion_group import subthreshold_vm
    from .infusion_group_ap import parameters_for_row
    ws = analysis_view(session)["wavesurfer"]
    if "vm_mV" not in ws:
        raise ValueError("Vm is unavailable in this recording")
    fs = float(session["wavesurfer"]["sampling_rate_hz"])
    events = session["infusions"]["measured_WS"]
    onset = (float(events["onset_s"][0]) if len(events["onset_s"]) else
             -float(session.get("metadata", {}).get("baseline_reference", {}).get("elapsed_from_infusion_s", 0)))
    raw = np.asarray(ws["vm_mV"], float)
    cleaned, info = subthreshold_vm(raw, fs, row["cell_type"], cancel,
                                   parameters=parameters_for_row(row), return_info=True)
    gaps = [[a/fs-onset, b/fs-onset] for a, b in finite_runs(np.where(np.isfinite(raw), np.nan, 0.))]
    def panel(values, label):
        return dict(line=preview_line(values, fs, onset, bounds, cancel=cancel), gaps_s=gaps,
                    edge_intervals_s=[], label=label, units="mV")
    return dict(time_label=preview_time_label(session), signals=dict(vm=panel(raw, "Raw Vm (QC gaps retained)")), ap_removal=info,
                peak_time_s=info["peak_indices"]/fs-onset, peak_voltage_mV=raw[info["peak_indices"]],
                removal_windows_s=info["merged_windows"]/fs-onset,
                cleaned_vm=panel(cleaned, "AP-removed Vm (analysis input)"),
                bounds_s=list(bounds) if bounds is not None else [-onset, len(raw)/fs-onset],
                infusion_intervals_s=np.column_stack([np.asarray(events["onset_s"])-onset, np.asarray(events["offset_s"])-onset]))


def load_ap_preview(row, parameters=None, bounds=None, cancel=lambda: False, cache=None):
    check_cancel(cancel)
    check_source(row)
    session = _load_trace_session(row, "trace_preview", cache=cache)
    preview = ap_preview(session, row, bounds, cancel)
    check_source(row)
    return preview


def load_ramp_preview(row, cancel=lambda: False, cache=None):
    check_cancel(cancel)
    check_source(row)
    session = _load_trace_session(row, "intrinsic", cache=cache)
    check_cancel(cancel)
    check_source(row)
    return {p: session_ramp(session, p) for p in ("pre", "post")}


def preview_time_label(session):
    measured = session["infusions"]["measured_WS"]["onset_s"]
    link = session.get("metadata", {}).get("baseline_reference", {})
    return "Seconds from first measured infusion onset" if len(measured) or "elapsed_from_infusion_s" in link else "Seconds from recording start (no infusion timing)"

"""Infusion group calculations, independent of both legacy analysis runners.

Every recording is analyzed on its saved WaveSurfer clock. QC gaps remain gaps.
Only derived summaries/spectra and reviewed event epochs are retained between
files; raw inputs are read-only.
"""
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.signal import get_window
from scipy.integrate import trapezoid
from scipy.stats import wilcoxon

from .infusion_group_ap import APRemovalParameters, parameters_for_row, remove_action_potentials
from .infusion_dataset import SUPPORTED_SCHEMAS, _read_node, load_dataset, load_sessions_slice, get_session, session_ramp
from .infusion_group_cache import session_revision_key
from .infusion_fp import canonical_fp_region
from .infusion_signals import mode_has_lfp, mode_has_vm
from .infusion_group_traces import finite_runs, filter_lfp, check_source, sample_ceiling
from .infusion_trimming import analysis_view, merged_ranges
from .video_storage import check_cancel
from .infusion_group_spectral import add_normalization
from .infusion_group_power import power_series, build_power_groups
from .infusion_group_identity import (group_unit, unit_type, trial_fields,
                                     resolve_lfp_regions, contributing_mice, select_lfp_trials, lfp_group_records)
from .infusion_linked import session_start
from .infusion_group_membership import (GroupExclusions, group_regions, matches_group, exclusion_audit,
                                        has_valid_group_metadata, is_explicit_none_value)
from .infusion_group_ramp_exclusions import RampGroupExclusions, ramp_exclusion_audit
from .infusion_group_ramp_comparison import build_ramp_comparisons
from .infusion_group_movement import (MOVEMENT_TYPES, MovementParameters, MovementGroupParameters,
    analyze_movement, build_movement_groups, attach_followup_movement_groups, review_signature)

_DEFAULT_LOAD_DATASET = load_dataset


@dataclass(frozen=True)
class GroupParameters:
    pre_start_s: float = -60.
    pre_end_s: float = 0.
    post_start_s: float = 0.
    post_end_s: float = 60.
    followup_start_s: float = 0.
    followup_end_s: float = 60.
    min_coverage: float = .8
    spectral_window_s: float = 2.
    spectral_step_s: float = .5
    lfp_filter_enabled: bool = True
    lfp_low_hz: float = 1.
    lfp_high_hz: float = 50.
    ramp_require_three: bool = False
    ramp_min_accepted_sweeps: int = 3
    bin_power_low_hz: float = 1.
    bin_power_high_hz: float = 10.
    interval_s: float = 5.
    movement_interval_s: float = 5.
    moving_window_s: float = 10.
    moving_step_s: float = 1.
    sd_pre_start_s: float = -60.
    sd_pre_end_s: float = 0.
    sd_post_start_s: float = 0.
    sd_post_end_s: float = 60.
    vm_frequency_low_hz: float = 1.
    vm_frequency_high_hz: float = 10.
    lfp_frequency_low_hz: float = 1.
    lfp_frequency_high_hz: float = 10.
    comparison_power_low_hz: float = 1.
    comparison_power_high_hz: float = 4.
    vm_power_remove_ap: bool = False

    def validate(self):
        if not isinstance(self.vm_power_remove_ap, (bool, np.bool_)):
            raise ValueError("Vm AP removal power option must be a boolean")
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError("Analysis parameters must be finite")
        if not self.pre_start_s < self.pre_end_s <= 0:
            raise ValueError("PRE offsets must increase and end at/before first infusion onset")
        if not 0 <= self.post_start_s < self.post_end_s:
            raise ValueError("POST offsets must increase and begin at/after final infusion offset")
        if not 0 <= self.followup_start_s < self.followup_end_s:
            raise ValueError("Follow-up bounds must increase from the later recording start")
        if not 0 < self.min_coverage <= 1:
            raise ValueError("Minimum coverage must be between 0 and 100%")
        if not 0 < self.spectral_step_s <= self.spectral_window_s:
            raise ValueError("Spectral timing requires 0 < step <= window duration")
        if not 0 < self.lfp_low_hz < self.lfp_high_hz:
            raise ValueError("LFP cutoffs require 0 < low < high")
        if not 0 < self.bin_power_low_hz < self.bin_power_high_hz:
            raise ValueError("Power time-course band requires 0 < low < high")
        if self.interval_s <= 0 or self.movement_interval_s <= 0:
            raise ValueError("Interval duration must be positive")
        if (isinstance(self.ramp_min_accepted_sweeps, bool)
                or not isinstance(self.ramp_min_accepted_sweeps, int) or self.ramp_min_accepted_sweeps < 1):
            raise ValueError("Minimum qualified ramp sweeps must be a positive integer")
        if not 0 < self.moving_step_s <= self.moving_window_s:
            raise ValueError("Moving timing requires 0 < step <= window duration")
        for prefix in ("vm_frequency", "lfp_frequency", "comparison_power"):
            if not 0 < getattr(self, prefix+"_low_hz") < getattr(self, prefix+"_high_hz"):
                raise ValueError(f"{prefix} requires 0 < low < high")
        if not self.sd_pre_start_s < self.sd_pre_end_s <= 0:
            raise ValueError("SD PRE offsets must increase and end at/before first infusion onset")
        if not 0 <= self.sd_post_start_s < self.sd_post_end_s:
            raise ValueError("SD POST offsets must increase and begin at/after final infusion offset")

    @property
    def overlap_fraction(self):
        return 1 - self.spectral_step_s / self.spectral_window_s

    def frequency_grid(self, signal="vm"):
        """Native-sized bins plus interpolated band endpoints when necessary."""
        width = self.spectral_window_s
        low, high = getattr(self, signal+"_frequency_low_hz"), getattr(self, signal+"_frequency_high_hz")
        bins = np.arange(np.ceil(low*width), np.floor(high*width)+1) / width
        return np.unique(np.r_[low, bins, high])

    def bin_frequency_grid(self):
        low, high, width = self.bin_power_low_hz, self.bin_power_high_hz, self.spectral_window_s
        bins = np.arange(np.ceil(low*width), np.floor(high*width)+1)/width
        return np.unique(np.r_[low, bins, high])


def discover_datasets(folder):
    """Discover supported infusion files only; never follow raw video inputs."""
    found = []
    for path in sorted(Path(folder).rglob("*.h5")):
        if ".partial." in path.name:
            continue
        try:
            with h5py.File(path, "r") as handle:
                if handle.attrs.get("schema_version") in SUPPORTED_SCHEMAS:
                    found.append(str(path.resolve()))
        except OSError:
            continue
    return found


def recording_key(row):
    """Logical acquisition identity for version conflicts, not cache allocation."""
    return (row["mouse_id"], row["recording_date"], row["source_recording_id"])


def read_catalog(paths, log=lambda message: None, cancel=lambda: False):
    """Read small metadata nodes only; loading the table does not read traces."""
    rows = []
    for path in dict.fromkeys(str(Path(p).resolve()) for p in paths):
        check_cancel(cancel)
        log(f"Reading intermediate metadata: {path}")
        with h5py.File(path, "r") as handle:
            version = handle.attrs.get("schema_version")
            if version not in SUPPORTED_SCHEMAS:
                raise ValueError(f"Not a supported infusion intermediate: {path}")
            meta = _read_node(handle["metadata"])
            if meta["schema_version"] != version:
                raise ValueError(f"Inconsistent dataset schema: {path}")
            owners = [(raw, cell["sessions"], _read_node(cell["metadata"]))
                      for raw, cell in handle["cells"].items()]
            if "lfp_sessions" in handle:
                owners.append((None, handle["lfp_sessions"], {}))
            if "fp_sessions" in handle:
                owners.append((None, handle["fp_sessions"], {}))
            for raw, sessions, cell in owners:
                for session_id, session in sessions.items():
                    info = _read_node(session["metadata"])
                    pairing = info.get("source_pairing", {})
                    date = str(info.get("recording_date", ""))
                    if not date and re.match(r"\d{4}-\d{2}-\d{2}", session_id):
                        date = session_id[:10]
                    source = info.get("source_recording_id") or Path(str(pairing.get("wavesurfer", "")).replace("\\", "/")).stem or session_id
                    region = cell.get("brain_regions", {})
                    ws_mode = _read_node(session["wavesurfer/recording_mode"]) if "wavesurfer/recording_mode" in session else ""
                    rec_mode = str(info.get("recording_mode") or ws_mode or ("lfp_only" if raw is None else "vm_lfp"))
                    has_vm_sig = raw is not None and mode_has_vm(rec_mode)
                    has_lfp_sig = mode_has_lfp(rec_mode)
                    has_vid = bool(
                        "video" in session and "cam0" in session["video"]
                        and (_read_node(session["video/available"]) if "video/available" in session else True)
                    )
                    fp_ch = session["fiber_photometry/channels"] if "fiber_photometry/channels" in session else None
                    has_fp_red = bool(fp_ch is not None and "red" in fp_ch)
                    has_fp_green = bool(fp_ch is not None and "green" in fp_ch)
                    fp_red_virus = str(_read_node(fp_ch["red/virus"])) if has_fp_red and "red/virus" in fp_ch else ""
                    fp_red_region = canonical_fp_region(
                        _read_node(fp_ch["red/brain_region"]) if has_fp_red and "red/brain_region" in fp_ch else info.get("fp_region", "")
                    ) if has_fp_red else ""
                    fp_green_virus = str(_read_node(fp_ch["green/virus"])) if has_fp_green and "green/virus" in fp_ch else ""
                    fp_green_region = canonical_fp_region(
                        _read_node(fp_ch["green/brain_region"]) if has_fp_green and "green/brain_region" in fp_ch else info.get("fp_region", "")
                    ) if has_fp_green else ""
                    row = dict(path=path, file_size=Path(path).stat().st_size,
                        file_mtime_ns=Path(path).stat().st_mtime_ns, schema=version,
                        mouse_id=str(meta["mouse_information"]["mouse_id"]), raw_cell_id=raw,
                        session_id=session_id, recording_date=date, source_recording_id=source,
                        recording_mode=rec_mode,
                        has_vm=has_vm_sig, has_lfp=has_lfp_sig, has_video=has_vid,
                        has_fp_red=has_fp_red, has_fp_green=has_fp_green,
                        fp_red_virus=fp_red_virus, fp_red_region=fp_red_region,
                        fp_green_virus=fp_green_virus, fp_green_region=fp_green_region,
                        treatment=str(info["treatment"]), dose_mg_kg=format(float(info["dose_mg_kg"]), "g"),
                        cell_type=str(cell.get("cell_type", "")),
                        vm_region=str(region.get("whole_cell") or ""),
                        lfp_region=str(info.get("lfp_region") or region.get("lfp") or ""),
                        baseline_reference=info.get("baseline_reference", {}))
                    onsets = session.get("infusions/measured_WS/onset_s")
                    row["has_measured_infusion"] = bool(onsets is not None and
                        np.isfinite(np.asarray(_read_node(onsets), float)).any())
                    for name in ("vm_region", "lfp_region"):
                        if row[name].upper() == "RSP":
                            row[name] = "RSC"
                    for period in ("pre", "post"):
                        ramp = session.get(f"ramps/{period}")
                        row[f"ramp_{period}"] = ("not_applicable" if not has_vm_sig else "not_recorded" if ramp is None
                            else _read_node(ramp["status"]) if "status" in ramp else "recorded")
                    treat_none = bool(str(row["treatment"] or "").strip()) and is_explicit_none_value(row["treatment"])
                    row["include_vm"] = has_vm_sig and not treat_none and not (bool(str(row["vm_region"] or "").strip()) and is_explicit_none_value(row["vm_region"])) and not (bool(str(row["cell_type"] or "").strip()) and is_explicit_none_value(row["cell_type"]))
                    row["include_lfp"] = has_lfp_sig and not treat_none and not (bool(str(row["lfp_region"] or "").strip()) and is_explicit_none_value(row["lfp_region"]))
                    row["include_ramp"] = row["include_vm"] and any(row["ramp_"+p] == "recorded" for p in ("pre", "post"))
                    row["include_movement"] = has_vid and not treat_none
                    row["include_fp"] = (has_fp_red or has_fp_green) and not treat_none
                    if not np.isfinite(float(row["dose_mg_kg"])) or float(row["dose_mg_kg"]) < 0:
                        raise ValueError(f"Invalid treatment dose in {path}: {session_id}")
                    row.update(trial_fields(row))
                    stamp = (_read_node(session["wavesurfer/acquisition_timestamp"])
                             if "wavesurfer/acquisition_timestamp" in session else np.nan)
                    start = recording_sweep_start(dict(metadata=info, wavesurfer=dict(acquisition_timestamp=stamp)), row)
                    row["acquisition_start"] = start.isoformat() if start is not None else ""
                    rows.append(row)
    counts = defaultdict(int)
    for row in rows:
        counts[recording_key(row)] += 1
    for row in rows:
        row["version_conflict"] = counts[recording_key(row)] > 1
        if row["version_conflict"]:
            row["include_vm"] = row["include_lfp"] = row["include_ramp"] = row["include_movement"] = row["include_fp"] = False
    return rows


def category_selection_rows(rows, category):
    """Apply the category's signal selections without changing catalog rows."""
    if category not in {"all", "movement", "infusion", "intrinsic", "fp"}:
        raise ValueError("Unknown analysis category")
    effective = []
    for source in rows:
        row = dict(source, _analysis_category=category)
        if category == "fp":
            row.update(include_vm=False, include_lfp=False, include_ramp=False, include_movement=False)
        else:
            row["include_fp"] = False
            if category == "infusion":
                row.update(include_ramp=False, include_movement=False)
            elif category == "intrinsic":
                row.update(include_vm=False, include_lfp=False, include_movement=False)
            elif category == "movement":
                row["include_ramp"] = False
                if not row.get("include_movement"):
                    row.update(include_vm=False, include_lfp=False)
        effective.append(row)
    return effective


class RevisionSelectionError(ValueError):
    """Expose all conflicting table rows for an explicit revision choice."""
    def __init__(self, conflicts):
        self.row_indices = tuple(index for copies in conflicts.values() for index, _ in copies)
        lines = []
        for (mouse, date, source), copies in conflicts.items():
            lines.append(f"Select only one saved version of {mouse} / {source} ({date}).")
            for index, row in copies:
                signals = ", ".join(signal.upper() for signal in ("vm", "lfp", "ramp", "movement", "fp")
                                    if row.get("include_" + signal))
                lines.append(f"Row {index + 1}: {row['path']}\n  Recording: {row['session_id']} | Selected: {signals}")
        lines.append("In the highlighted rows, keep the copy you want to use and uncheck Vm, LFP, Ramp and Movement "
                     "on the other copies. Then run the analysis again. Group exclusions keep individual recordings "
                     "selected, so they do not resolve duplicate saved versions.")
        super().__init__("\n\n".join(lines))


def validate_source_revisions(rows):
    """Shared acquisition-revision check, independent of analysis signal gates."""
    revisions = defaultdict(list)
    for index, row in enumerate(rows):
        if any(row.get("include_"+signal) for signal in ("vm", "lfp", "ramp", "movement", "fp")):
            revisions[recording_key(row)].append((index, row))
    conflicts = {key: copies for key, copies in revisions.items() if len(copies) > 1}
    if conflicts:
        raise RevisionSelectionError(conflicts)


def validate_selection(rows):
    validate_source_revisions(rows)
    selected = []
    for source in rows:
        row = dict(source)
        if str(row.get("treatment") or "").strip() and is_explicit_none_value(row.get("treatment")):
            row["include_vm"] = row["include_lfp"] = row["include_ramp"] = row["include_movement"] = row["include_fp"] = False
        if ((str(row.get("vm_region") or "").strip() and is_explicit_none_value(row.get("vm_region")))
                or (str(row.get("cell_type") or "").strip() and is_explicit_none_value(row.get("cell_type")))):
            row["include_vm"] = row["include_ramp"] = False
        if str(row.get("lfp_region") or "").strip() and is_explicit_none_value(row.get("lfp_region")):
            row["include_lfp"] = False
        if any(row.get("include_" + s) for s in ("vm", "lfp", "ramp", "movement", "fp")):
            selected.append(row)
    if not selected:
        raise ValueError("Select at least one recording/signal")
    resolve_lfp_regions(selected)
    for row in selected:
        if not row["recording_date"]:
            raise ValueError(f"Missing acquisition date for {row['session_id']}; update the source metadata before grouping cells")
        for signal in ("vm", "lfp"):
            if row.get("include_" + signal) and not row[signal + "_region"]:
                raise ValueError(f"Missing {signal.upper()} brain region for {row['session_id']}")
        if row.get("include_vm") or row.get("include_ramp"):
            if row["raw_cell_id"] is None or not row["cell_type"] or not row["vm_region"]:
                raise ValueError("Vm/ramp grouping requires a patched cell, reviewed cell type and Whole-cell region")
    return selected


def subthreshold_vm(values, fs, cell_type, cancel=lambda: False, return_peaks=False,
                    parameters=None, return_info=False):
    """Use identical configured removal for previews, metrics and spike counts."""
    parameters = parameters or APRemovalParameters.for_cell_type(cell_type)
    clean, info = remove_action_potentials(values, fs, parameters, cancel)
    if return_info:
        return clean, info
    return (clean, info["peak_indices"]) if return_peaks else clean


def _cached_subthreshold_vm(values, fs, row, cancel=lambda: False, cache=None):
    ap_params = parameters_for_row(row)
    if cache is None:
        return subthreshold_vm(values, fs, row["cell_type"], cancel, parameters=ap_params, return_info=True)
    key = (
        session_revision_key(row),
        str(row.get("cell_type", "")),
        float(fs),
        tuple(sorted(asdict(ap_params).items())),
    )
    return cache.get_or_compute(
        cache.ap_vm,
        key,
        lambda: subthreshold_vm(values, fs, row["cell_type"], cancel, parameters=ap_params, return_info=True),
    )


def _cached_filter_lfp(values, fs, row, parameters, cancel=lambda: False, cache=None):
    if cache is None:
        return filter_lfp(values, fs, parameters, cancel)
    key = (
        session_revision_key(row),
        float(fs),
        bool(parameters.lfp_filter_enabled),
        float(parameters.lfp_low_hz),
        float(parameters.lfp_high_hz),
    )
    return cache.get_or_compute(
        cache.lfp,
        key,
        lambda: filter_lfp(values, fs, parameters, cancel),
    )


def window_summary(values, fs, bounds, min_coverage):
    start, stop = bounds
    lo, hi = max(0, sample_ceiling(start, fs)), min(len(values), sample_ceiling(stop, fs))
    samples = values[lo:max(lo, hi)]
    finite = samples[np.isfinite(samples)]
    count = len(finite)
    coverage = min(1., count / ((stop-start)*fs))
    eligible = count > 0 and coverage + 1e-12 >= min_coverage
    return dict(start_s=float(start), end_s=float(stop), valid_samples=count,
                valid_duration_s=count/fs, coverage=coverage,
                mean=float(np.mean(finite)) if eligible else np.nan,
                sd=float(np.std(finite, ddof=0)) if eligible else np.nan,
                reason="" if eligible else "Insufficient valid window coverage")


def spectral_window_summary(spectrum, fs, onset, bounds, parameters, band=False):
    """Average complete windows inside arbitrary bounds, including absent coverage."""
    start, stop = bounds
    half, step = spectrum["effective_window_s"]/2, parameters.spectral_step_s
    times = spectrum["time_s"]
    first = int(np.ceil((start-onset+half)/step-1e-9))
    last = int(np.floor((stop-onset-half)/step+1e-9))
    expected = max(0, last-first+1)
    sample_starts = np.rint((onset+times-half)*fs)
    selected = ((times >= first*step-1e-9) & (times <= last*step+1e-9)
                & (sample_starts/fs >= start-1e-9)
                & ((sample_starts+round(2*half*fs))/fs <= stop+1e-9))
    psd = spectrum["bin_psd" if band else "psd"]
    frequency = spectrum["bin_frequency_hz" if band else "frequency_hz"]
    valid = selected & np.isfinite(psd).all(axis=0)
    count = int(valid.sum())
    coverage = count/expected if expected else 0.
    reason = spectrum.get("bin_power_reason", "") if band else ""
    if not count or coverage+1e-12 < parameters.min_coverage:
        reason = reason or "Insufficient complete spectral windows"
    mean = np.mean(psd[:, valid], axis=1) if not reason else np.full(len(frequency), np.nan)
    return dict(psd=mean, power=float(trapezoid(mean, frequency)) if not reason else np.nan,
                spectral_windows=count, spectral_coverage=coverage, spectral_reason=reason)


def _interp_matrix(target_freq, native_freq, power_2d):
    """Vectorized 1-D linear interpolation across all valid windows (matches np.interp)."""
    target_freq = np.asarray(target_freq, float)
    native_freq = np.asarray(native_freq, float)
    if len(native_freq) == 1:
        return np.repeat(power_2d[:, :1].T, len(target_freq), axis=0)
    idx = np.searchsorted(native_freq, target_freq, side="right") - 1
    idx = np.clip(idx, 0, len(native_freq) - 2)
    denom = native_freq[idx + 1] - native_freq[idx]
    weight = np.where(denom > 0, (target_freq - native_freq[idx]) / denom, 0.0)
    weight = np.where(target_freq <= native_freq[0], 0.0, np.where(target_freq >= native_freq[-1], 1.0, weight))
    return (1.0 - weight)[:, None] * power_2d[:, idx].T + weight[:, None] * power_2d[:, idx + 1].T


def _compute_raw_stft(values, fs, onset, width, step, max_freq_hz, cancel=lambda: False):
    """Chunked vectorized Hann modified periodograms matching scipy.signal.periodogram."""
    count = round(width * fs)
    half = count / fs / 2
    first = int(np.ceil((0 - onset + half) / step - 1e-9))
    last = int(np.floor((len(values) / fs - onset - half) / step + 1e-9))
    indices = np.arange(first, last + 1, dtype=np.int64)
    times = indices * step
    starts = np.rint((onset + times - half) * fs).astype(np.int64)
    in_bounds = (starts >= 0) & (starts + count <= len(values))
    valid_pos = []
    for pos in np.flatnonzero(in_bounds):
        s = int(starts[pos])
        if np.isfinite(values[s:s + count]).all():
            valid_pos.append(pos)
    valid_pos = np.asarray(valid_pos, dtype=np.int64)
    native_freq = np.fft.rfftfreq(count, d=1.0 / fs)
    keep_bins = int(np.searchsorted(native_freq, max_freq_hz, side="right")) + 1
    keep_bins = max(2, min(len(native_freq), keep_bins))
    kept_freq = native_freq[:keep_bins]
    if not len(valid_pos):
        return dict(native_freq=kept_freq, times=times, valid_pos=valid_pos,
                    power=np.empty((0, keep_bins), float),
                    max_cached_hz=float(kept_freq[-1]), effective_window_s=count / fs,
                    native_spacing_hz=fs / count)
    win = np.asarray(get_window("hann", count, fftbins=True), float)
    scale = 1.0 / (fs * float(np.dot(win, win)))
    power_chunks = []
    chunk_size = 128
    even = (count % 2) == 0
    for offset in range(0, len(valid_pos), chunk_size):
        check_cancel(cancel)
        batch_pos = valid_pos[offset:offset + chunk_size]
        batch = np.empty((len(batch_pos), count), float)
        for row_i, pos in enumerate(batch_pos):
            s = int(starts[pos])
            batch[row_i] = values[s:s + count]
        batch -= np.mean(batch, axis=1, keepdims=True)
        batch *= win
        spec = np.fft.rfft(batch, axis=1)
        mag2 = (spec.real ** 2 + spec.imag ** 2) * scale
        if even:
            if count > 2:
                mag2[:, 1:-1] *= 2.0
        else:
            if count > 1:
                mag2[:, 1:] *= 2.0
        power_chunks.append(mag2[:, :keep_bins])
    return dict(native_freq=kept_freq, times=times, valid_pos=valid_pos,
                power=np.vstack(power_chunks), max_cached_hz=float(kept_freq[-1]),
                effective_window_s=count / fs, native_spacing_hz=fs / count)


def spectral_series(values, fs, onset, intervals, bounds, parameters, cancel=lambda: False, signal="vm",
                    cache=None, cache_key=None):
    """Sliding modified periodograms; PRE/POST averages are Welch-style PSDs.

    Integer hop indices relative to infusion onset keep fractional-second grids
    identical across recordings. Never pad or bridge invalid samples.
    """
    parameters.validate()
    if not np.isfinite(fs) or fs/2 <= getattr(parameters, signal+"_frequency_high_hz"):
        raise ValueError("Spectral frequency range must be below Nyquist")
    width = parameters.spectral_window_s
    step = parameters.spectral_step_s
    count = round(width*fs)
    if count < 2 or step*fs < 1:
        raise ValueError("Spectral window needs at least two samples and step at least one sample")
    frequencies = parameters.frequency_grid(signal)
    low, high = parameters.comparison_power_low_hz, parameters.comparison_power_high_hz
    comparison_frequencies = np.unique(np.r_[low, np.arange(np.ceil(low*width), np.floor(high*width)+1)/width, high])
    bin_reason = "" if parameters.bin_power_high_hz < fs/2 else "Interval power band must be below Nyquist"
    bin_frequencies = (parameters.bin_frequency_grid() if not bin_reason
                       else np.array([parameters.bin_power_low_hz, parameters.bin_power_high_hz]))
    requested_max_hz = max(
        float(frequencies[-1]),
        float(comparison_frequencies[-1]) if high < fs / 2 else 0.0,
        float(bin_frequencies[-1]) if not bin_reason else 0.0,
    )
    cache_max_hz = min(fs / 2.0, max(500.0, requested_max_hz))
    raw_stft = None
    if cache is not None and cache_key is not None:
        cached = cache.get(cache.stft, cache_key)
        if cached is not None and cached["max_cached_hz"] + 1e-9 >= requested_max_hz:
            raw_stft = cached
    if raw_stft is None:
        raw_stft = _compute_raw_stft(values, fs, onset, width, step, cache_max_hz, cancel=cancel)
        if cache is not None and cache_key is not None:
            cache.put(cache.stft, cache_key, raw_stft)
    times = raw_stft["times"]
    valid_pos = raw_stft["valid_pos"]
    native_freq = raw_stft["native_freq"]
    power_2d = raw_stft["power"]
    comparison_psd = np.full((len(comparison_frequencies), len(times)), np.nan)
    psd = np.full((len(frequencies), len(times)), np.nan)
    bin_psd = np.full((len(bin_frequencies), len(times)), np.nan)
    if len(valid_pos):
        psd[:, valid_pos] = _interp_matrix(frequencies, native_freq, power_2d)
        if not bin_reason:
            bin_psd[:, valid_pos] = _interp_matrix(bin_frequencies, native_freq, power_2d)
        if high < fs / 2:
            comparison_psd[:, valid_pos] = _interp_matrix(comparison_frequencies, native_freq, power_2d)
    infusion = np.zeros(len(times), dtype=float)
    for start, stop in intervals:
        infusion[(times >= start-onset) & (times < stop-onset)] = 1.
    result = dict(frequency_hz=frequencies, time_s=times, psd=psd, infusion_fraction=infusion,
                  bin_frequency_hz=bin_frequencies, bin_psd=bin_psd, bin_power_reason=bin_reason,
                  window_s=width, step_s=step, overlap_fraction=parameters.overlap_fraction,
                  native_frequency_spacing_hz=raw_stft["native_spacing_hz"], effective_window_s=raw_stft["effective_window_s"],
                  comparison_frequency_hz=comparison_frequencies, comparison_psd=comparison_psd,
                  comparison_power_low_hz=low, comparison_power_high_hz=high,
                  method="Hann modified periodogram; constant detrend; density; mean of eligible windows (Welch-style)")
    for period, (start, stop) in bounds.items():
        result.update({period+"_"+key: value for key, value in
                       spectral_window_summary(result, fs, onset, (start, stop), parameters).items()})
    add_normalization(result, bounds, onset, fs, parameters, signal)
    return result


def interval_bins(values, fs, onset, intervals, spectrum, parameters, raw_vm=None, peaks=None,
                  cancel=lambda: False, include_power=True):
    """Native-sample means/rates; optional band summaries for legacy callers."""
    duration = parameters.interval_s
    if duration*fs < 1:
        raise ValueError("Interval duration must include at least one native sample")
    edges = np.arange(int(np.floor(-onset/duration+1e-9)), int(np.ceil((len(values)/fs-onset)/duration-1e-9))+1)*duration
    starts, ends = edges[:-1], edges[1:]
    result = dict(start_s=starts, end_s=ends, time_s=starts+duration/2, interval_s=duration)
    fields = ("mean", "coverage", "valid_duration_s", "infusion_fraction")
    if include_power:
        result.update(power_low_hz=parameters.bin_power_low_hz, power_high_hz=parameters.bin_power_high_hz)
        fields += ("power", "spectral_coverage", "spectral_windows")
    if raw_vm is not None:
        fields += ("firing_rate", "spike_count", "vm_valid_duration_s", "firing_rate_coverage")
    for name in fields:
        result[name] = np.full(len(starts), np.nan)
    for name in ("mean_reason",) + (("power_reason",) if include_power else ()) + (("firing_rate_reason",) if raw_vm is not None else ()):
        result[name] = []
    peak_samples = np.unique(np.asarray(peaks if peaks is not None else [], dtype=np.int64))
    for i, relative in enumerate(starts):
        check_cancel(cancel)
        start, stop = onset+relative, onset+ends[i]
        summary = window_summary(values, fs, (start, stop), parameters.min_coverage)
        for name in ("mean", "coverage", "valid_duration_s"):
            result[name][i] = summary[name]
        result["mean_reason"].append(summary["reason"])
        if include_power:
            power = spectral_window_summary(spectrum, fs, onset, (start, stop), parameters, band=True)
            reason = power["spectral_reason"] or summary["reason"]
            if not reason:
                result["power"][i] = power["power"]
            result["spectral_windows"][i], result["spectral_coverage"][i] = power["spectral_windows"], power["spectral_coverage"]
            result["power_reason"].append(reason)
        result["infusion_fraction"][i] = sum(max(0., min(stop, b)-max(start, a)) for a, b in intervals)/duration
        if raw_vm is not None:
            raw = window_summary(raw_vm, fs, (start, stop), parameters.min_coverage)
            # Assign by integer sample bounds, as with the half-open means.
            lo, hi = sample_ceiling(start, fs), sample_ceiling(stop, fs)
            count = int(np.count_nonzero((peak_samples >= lo) & (peak_samples < hi)))
            result["spike_count"][i] = count
            result["vm_valid_duration_s"][i] = raw["valid_duration_s"]
            result["firing_rate_coverage"][i] = raw["coverage"]
            result["firing_rate_reason"].append(raw["reason"])
            if not raw["reason"]:
                result["firing_rate"][i] = count/raw["valid_duration_s"]
    baseline_bounds = (onset+parameters.pre_start_s, onset+parameters.pre_end_s)
    baseline = window_summary(values, fs, baseline_bounds, parameters.min_coverage)
    result.update({"baseline_"+k: v for k, v in baseline.items() if k != "sd"})
    result["baseline_mean_reason"] = baseline["reason"]
    metrics = ["mean"]
    if include_power:
        power = spectral_window_summary(spectrum, fs, onset, baseline_bounds, parameters, band=True)
        result.update({"baseline_"+k: v for k, v in power.items() if k != "psd"})
        result["baseline_power_reason"] = power["spectral_reason"] or baseline["reason"]
        if result["baseline_power_reason"]:
            result["baseline_power"] = np.nan
        metrics.append("power")
    if raw_vm is not None:
        raw = window_summary(raw_vm, fs, baseline_bounds, parameters.min_coverage)
        lo, hi = (sample_ceiling(t, fs) for t in baseline_bounds)
        count = int(np.count_nonzero((peak_samples >= lo) & (peak_samples < hi)))
        result.update(baseline_spike_count=count, baseline_vm_valid_duration_s=raw["valid_duration_s"],
                      baseline_firing_rate_coverage=raw["coverage"], baseline_firing_rate_reason=raw["reason"],
                      baseline_firing_rate=count/raw["valid_duration_s"] if not raw["reason"] else np.nan)
        metrics.append("firing_rate")
    for metric in metrics:
        result[metric+"_delta"] = result[metric]-result["baseline_"+metric]
        result[metric+"_delta_reason"] = ["Baseline: "+result["baseline_"+metric+"_reason"]
            if result["baseline_"+metric+"_reason"] else reason for reason in result[metric+"_reason"]]
    if include_power:
        result["power_normalization"] = "pre_subtraction"
        result["power_units"] = spectrum["power_units"]
    return result


def moving_windows(values, fs, onset, intervals, spectrum, parameters, raw_vm=None,
                   peaks=None, exclusions=(), cancel=lambda: False):
    """Centered overlapping windows on the native clock, relative to first DO2."""
    values = np.asarray(values, float)
    width, step = parameters.moving_window_s, parameters.moving_step_s
    if width*fs < 1:
        raise ValueError("Moving window must include at least one native sample")
    first = int(np.ceil((width/2-onset)/step-1e-9))
    last = int(np.floor((len(values)/fs-onset-width/2)/step+1e-9))
    count = max(0, last-first+1)
    if count > 100000:
        raise ValueError("Moving step creates more than 100,000 points; increase the step")
    centers = np.arange(first, first+count, dtype=np.int64)*step
    starts, ends = centers-width/2, centers+width/2
    absolute_starts, absolute_ends = onset+starts, onset+ends
    result = dict(start_s=starts, end_s=ends, time_s=centers, window_s=width, step_s=step)

    def native_summary(data):
        data = np.asarray(data, float)
        finite = np.isfinite(data)
        counts = np.r_[0, np.cumsum(finite, dtype=np.int64)]
        totals = np.r_[0., np.cumsum(np.where(finite, data, 0.), dtype=float)]
        def bounds(times):
            scaled = times*fs
            nearest = np.rint(scaled)
            index = np.where(np.abs(scaled-nearest) <= 1e-6, nearest, np.ceil(scaled))
            return np.clip(index.astype(np.int64), 0, len(data))
        lo, hi = bounds(absolute_starts), bounds(absolute_ends)
        valid = counts[hi]-counts[lo]
        coverage = np.minimum(1., valid/(width*fs))
        mean = np.divide(totals[hi]-totals[lo], valid,
                         out=np.full(count, np.nan), where=valid > 0)
        mean[coverage+1e-12 < parameters.min_coverage] = np.nan
        return mean, valid/fs, coverage, lo, hi

    excluded = np.zeros(count, dtype=bool)
    for start, stop in exclusions:
        excluded |= (absolute_starts < stop) & (absolute_ends > start)
    mean, valid_s, coverage, _, _ = native_summary(values)
    mean[excluded] = np.nan
    result.update(mean=mean, coverage=coverage, valid_duration_s=valid_s,
                  mean_reason=["Overlaps QC exclusion" if bad else
                               "" if np.isfinite(value) else "Insufficient valid window coverage"
                               for bad, value in zip(excluded, mean)])
    result["infusion_fraction"] = np.full(count, np.nan)
    for i, (start, stop) in enumerate(zip(absolute_starts, absolute_ends)):
        check_cancel(cancel)
        result["infusion_fraction"][i] = sum(max(0., min(stop, b)-max(start, a))
                                             for a, b in intervals)/width

    baseline_bounds = (onset+parameters.pre_start_s, onset+parameters.pre_end_s)
    baseline = window_summary(values, fs, baseline_bounds, parameters.min_coverage)
    result.update({"baseline_"+key: value for key, value in baseline.items() if key != "sd"})
    result["baseline_mean_reason"] = baseline["reason"]
    metrics = ["mean"]
    for metric in metrics:
        result[metric+"_delta"] = result[metric]-result["baseline_"+metric]
        result[metric+"_delta_reason"] = ["Baseline: "+result["baseline_"+metric+"_reason"]
            if result["baseline_"+metric+"_reason"] else reason for reason in result[metric+"_reason"]]
    return result


# Backward-compatible entry point; duration now comes from GroupParameters.
ten_second_bins = interval_bins


def recording_sweep_start(session, row=None):
    """Resolve WaveSurfer sweep start datetime from run clock, catalog metadata, or session ID."""
    row = row or {}
    if isinstance(session, dict) and "wavesurfer" in session:
        start = session_start(dict(session, metadata=session.get("metadata", {})))
        if start is not None:
            return start
    acq = str(row.get("acquisition_start") or "").strip()
    if acq:
        try:
            return datetime.fromisoformat(acq)
        except ValueError:
            pass
    meta = session.get("metadata", {}) if isinstance(session, dict) else {}
    pairing = meta.get("source_pairing", {}) if isinstance(meta, dict) else {}
    for candidate in (
        row.get("session_id", ""),
        meta.get("session_id", ""),
        row.get("source_recording_id", ""),
        pairing.get("video", ""),
    ):
        match = re.search(r"(\d{4}-\d{2}-\d{2})T(\d{2})[-:](\d{2})[-:](\d{2}(?:\.\d+)?)", str(candidate))
        if match:
            date_part, hh, mm, ss = match.groups()
            try:
                base = datetime.fromisoformat(f"{date_part}T{hh}:{mm}:00")
                return base + timedelta(seconds=float(ss))
            except ValueError:
                pass
    rec_date = str(row.get("recording_date") or meta.get("recording_date") or "").strip()
    ws = session.get("wavesurfer", {}) if isinstance(session, dict) else {}
    stamp = float(ws.get("acquisition_timestamp", np.nan)) if isinstance(ws, dict) else np.nan
    if rec_date and np.isfinite(stamp):
        try:
            return datetime.fromisoformat(rec_date) + timedelta(seconds=stamp)
        except ValueError:
            pass
    return None


def post_infusion_recording_interval(
    raw_vm,
    fs,
    start_from_onset_s,
    infusion_end_from_onset_s=0.0,
    *,
    sweep_start_iso="",
    onset_from_sweep_start_s=None,
    offset_from_sweep_start_s=None,
):
    """Compute post-infusion sweep bounds, valid Vm coverage, and infusion wall-clock timestamps."""
    raw = np.asarray(raw_vm, dtype=float)
    fs = float(fs)
    start_s = float(start_from_onset_s)
    end_s = start_s + len(raw) / fs
    infusion_end_s = max(0.0, float(infusion_end_from_onset_s))
    onset_s = float(-start_s) if onset_from_sweep_start_s is None else float(onset_from_sweep_start_s)
    offset_s = float(onset_s + infusion_end_s) if offset_from_sweep_start_s is None else float(offset_from_sweep_start_s)
    sweep_start_iso = str(sweep_start_iso or "").strip()
    infusion_onset_iso = ""
    infusion_offset_iso = ""
    if sweep_start_iso:
        try:
            sweep_dt = datetime.fromisoformat(sweep_start_iso)
            infusion_onset_iso = (sweep_dt + timedelta(seconds=onset_s)).isoformat()
            infusion_offset_iso = (sweep_dt + timedelta(seconds=offset_s)).isoformat()
        except ValueError:
            pass
    finite = np.isfinite(raw)
    edges = np.flatnonzero(np.diff(np.r_[False, finite, False])).reshape(-1, 2)
    runs_s = start_s + edges / fs if len(edges) else np.empty((0, 2), dtype=float)

    def clip_after(reference_s):
        clipped = [
            [max(0.0, float(s0 - reference_s)), float(s1 - reference_s)]
            for s0, s1 in runs_s if s1 > reference_s
        ]
        segments = np.asarray(clipped, dtype=float) if clipped else np.empty((0, 2), dtype=float)
        duration = float(np.sum(segments[:, 1] - segments[:, 0])) if len(segments) else 0.0
        first_valid = float(segments[0, 0]) if len(segments) else np.nan
        last_valid = float(segments[-1, 1]) if len(segments) else np.nan
        return segments, first_valid, last_valid, duration

    seg_onset, onset_valid_start, onset_valid_end, onset_valid_dur = clip_after(0.0)
    seg_after_end, end_valid_start, end_valid_end, end_valid_dur = clip_after(infusion_end_s)
    post_onset_start = max(0.0, start_s)
    post_onset_end = max(0.0, end_s)
    post_end_start = max(0.0, start_s - infusion_end_s)
    post_end_end = max(0.0, end_s - infusion_end_s)
    return dict(
        sweep_start_iso=sweep_start_iso,
        infusion_onset_iso=infusion_onset_iso,
        infusion_offset_iso=infusion_offset_iso,
        onset_from_sweep_start_s=onset_s,
        offset_from_sweep_start_s=offset_s,
        recording_start_from_onset_s=start_s,
        recording_end_from_onset_s=end_s,
        infusion_duration_s=infusion_end_s,
        post_onset_start_s=post_onset_start,
        post_onset_end_s=post_onset_end,
        post_onset_span_s=max(0.0, post_onset_end - post_onset_start),
        valid_post_onset_start_s=onset_valid_start,
        valid_post_onset_end_s=onset_valid_end,
        valid_post_onset_duration_s=onset_valid_dur,
        valid_segments_from_onset_s=seg_onset,
        post_end_start_s=post_end_start,
        post_end_end_s=post_end_end,
        post_end_span_s=max(0.0, post_end_end - post_end_start),
        valid_post_end_start_s=end_valid_start,
        valid_post_end_end_s=end_valid_end,
        valid_post_end_duration_s=end_valid_dur,
        valid_segments_after_end_s=seg_after_end,
    )


from .infusion_group_ramps import summarize_ramps as ramp_summary, build_ramp_groups


def infusion_bounds(session, parameters):
    """Half-open comparison bounds on the uncompressed WaveSurfer clock."""
    events = session["infusions"]["measured_WS"]
    starts, stops = np.asarray(events["onset_s"], float), np.asarray(events["offset_s"], float)
    if not len(starts) or len(starts) != len(stops) or not np.isfinite(np.r_[starts, stops]).all() or np.any(stops <= starts):
        raise ValueError("Pre/post analysis requires complete measured WaveSurfer infusion intervals")
    if np.any(starts[1:] < stops[:-1]):
        raise ValueError("Measured infusion intervals overlap or are not ordered")
    onset, offset = float(starts[0]), float(stops[-1])
    bounds = dict(pre=(onset+parameters.pre_start_s, onset+parameters.pre_end_s),
                  post=(offset+parameters.post_start_s, offset+parameters.post_end_s))
    return starts, stops, bounds


def analyze_recording(session, row, parameters, cancel=lambda: False,
                      movement_parameters=None, movement_group_parameters=None, cache=None):
    parameters.validate()
    row = dict(row)
    start = recording_sweep_start(session, row)
    if start is not None:
        row["acquisition_start"] = start.isoformat()
    if row.get("include_vm") or row.get("include_movement") and row["raw_cell_id"] is not None:
        row["ap_removal"] = asdict(parameters_for_row(row))
    result = dict(metadata=dict(row, baseline_reference=session.get("metadata", {}).get("baseline_reference", {}), **trial_fields(row)), infusion_intervals_s=np.empty((0, 2)),
                  qc_exclusions=session.get("qc_exclusions", {}), signals={}, issues=[])
    if row.get("include_ramp") and row["raw_cell_id"] is not None:
        result["ramp"] = ramp_summary(session, parameters)
    if not any(row.get("include_"+s) for s in ("vm", "lfp", "movement")):
        return result
    try:
        starts, stops, bounds = infusion_bounds(session, parameters)
    except ValueError as error:
        if "ramp" not in result:
            raise
        result["issues"].append(dict(signal="continuous", reason=str(error)))
        return result
    onset = float(starts[0])
    sd_bounds = dict(pre=(onset+parameters.sd_pre_start_s, onset+parameters.sd_pre_end_s),
                     post=(float(stops[-1])+parameters.sd_post_start_s, float(stops[-1])+parameters.sd_post_end_s))
    result["infusion_intervals_s"] = np.column_stack([starts-onset, stops-onset])
    ws = analysis_view(session)["wavesurfer"]
    fs = float(session["wavesurfer"]["sampling_rate_hz"])
    result["available_signals"] = [signal for signal, field in (("vm", "vm_mV"), ("lfp", "lfp_uV")) if field in ws]
    processed = {}
    rev_key = session_revision_key(row) if cache is not None else None
    for signal, field in (("vm", "vm_mV"), ("lfp", "lfp_uV")):
        if not row.get("include_" + signal):
            continue
        if field not in ws:
            result["issues"].append(dict(signal=signal, reason=f"No saved {signal.upper()} trace"))
            continue
        try:
            recorded = np.asarray(ws[field], float)
            values = recorded
            raw_vm, peaks = None, None
            filter_info, ap_info = {}, {}
            if signal == "vm":
                raw_vm = values
                values, ap_info = _cached_subthreshold_vm(values, fs, row, cancel, cache=cache)
                peaks = ap_info["peak_indices"]
            else:
                try:
                    values, filter_info = _cached_filter_lfp(values, fs, row, parameters, cancel, cache=cache)
                except ValueError as error:
                    # A voltage-filter problem must not discard recorded-signal power.
                    if row.get("_analysis_category") == "movement":
                        raise
                    values = np.full(recorded.shape, np.nan)
                    filter_info = dict(enabled=parameters.lfp_filter_enabled, reason=str(error))
                    result["issues"].append(dict(signal="lfp_voltage", reason=str(error)))
            if row.get("include_movement"):
                processed[signal] = values
            if row.get("_analysis_category") == "movement":
                continue
            summaries = {period: window_summary(values, fs, span, parameters.min_coverage) for period, span in bounds.items()}
            sd_summaries = {period: window_summary(values, fs, span, parameters.min_coverage) for period, span in sd_bounds.items()}
            use_ap_removed = signal == "vm" and bool(parameters.vm_power_remove_ap)
            spectral_input = values if use_ap_removed else recorded
            ap_cache_key = (
                ("ap_removed", str(row.get("cell_type", "")), tuple(sorted(asdict(parameters_for_row(row)).items())))
                if use_ap_removed else "recorded"
            )
            stft_key = (
                rev_key, signal, ap_cache_key,
                float(parameters.spectral_window_s), float(parameters.spectral_step_s),
                float(onset), float(fs),
            ) if cache is not None else None
            spectrum = spectral_series(spectral_input, fs, onset, zip(starts, stops), bounds, parameters, cancel, signal,
                                       cache=cache, cache_key=stft_key)
            spectrum.update(
                input_signal="ap_removed" if use_ap_removed else "recorded",
                ap_removal_applied=use_ap_removed,
                lfp_filter_applied=False,
                temporal_smoothing="none",
            )
            raw_power = power_series(spectrum, parameters)
            moving = moving_windows(values, fs, onset, list(zip(starts, stops)), spectrum,
                parameters, raw_vm, peaks, merged_ranges(result["qc_exclusions"].get("intervals", []), signal), cancel)
            bins = interval_bins(values, fs, onset, list(zip(starts, stops)), spectrum,
                parameters, raw_vm, peaks, cancel, include_power=False) if signal == "vm" else None
            # Retain compact moving results, not a second full spectral matrix.
            spectrum.pop("bin_psd")
        except ValueError as error:
            result["issues"].append(dict(signal=signal, reason=str(error)))
            continue
        for period in bounds:
            power_window = window_summary(spectral_input, fs, bounds[period], parameters.min_coverage)
            if power_window["reason"]:
                spectrum[period + "_psd"][:] = np.nan
                spectrum[period + "_power"] = np.nan
                spectrum[period + "_spectral_reason"] = power_window["reason"]
                spectrum[period + "_comparison_power"] = np.nan
                spectrum[period + "_comparison_reason"] = power_window["reason"]
        result["signals"][signal] = dict(windows=summaries, sd_windows=sd_summaries, spectrum=spectrum,
            power_series=raw_power, filter=filter_info, moving=moving, bins=bins)
        if signal == "vm":
            result["signals"][signal]["ap_removal"] = ap_info
            result["signals"][signal]["post_infusion_interval"] = post_infusion_recording_interval(
                raw_vm, fs, -onset, float(stops[-1]) - onset,
                sweep_start_iso=row.get("acquisition_start", ""),
                onset_from_sweep_start_s=onset,
                offset_from_sweep_start_s=float(stops[-1]),
            )
    if row.get("include_movement"):
        for signal, field in (("vm", "vm_mV"), ("lfp", "lfp_uV")):
            if signal in processed or field not in ws:
                continue
            try:
                values = np.asarray(ws[field], float)
                if signal == "vm":
                    values, _ = _cached_subthreshold_vm(values, fs, row, cancel, cache=cache)
                else:
                    values, _ = _cached_filter_lfp(values, fs, row, parameters, cancel, cache=cache)
                processed[signal] = values
            except ValueError as error:
                result["issues"].append(dict(signal="movement_"+signal, reason=str(error)))
        result["movement"] = analyze_movement(session, row, movement_parameters or MovementParameters(),
            parameters, processed, row.get("movement_reviews", {}), cancel,
            movement_group_parameters=movement_group_parameters, cache=cache)
    return result


def analyze_followup(session, row, parameters, reference, reference_session,
                     movement_parameters=None, cancel=lambda: False, movement_group_parameters=None, cache=None):
    """Analyze a pulse-free sweep on elapsed time from its linked infusion."""
    link = session["metadata"]["baseline_reference"]
    offset = float(link["elapsed_from_infusion_s"])
    span = (parameters.followup_start_s, parameters.followup_end_s)
    fs = float(session["wavesurfer"]["sampling_rate_hz"])
    ws = analysis_view(session)["wavesurfer"]
    result = dict(metadata=dict(row, baseline_reference=link, **trial_fields(reference["metadata"])), infusion_intervals_s=np.empty((0, 2)),
                  qc_exclusions=session.get("qc_exclusions", {}), signals={}, issues=[],
                  available_signals=[name for name, field in (("vm", "vm_mV"), ("lfp", "lfp_uV")) if field in ws],
                  linked_followup=True)
    processed = {}
    rev_key = session_revision_key(row) if cache is not None else None
    if row.get("include_ramp") and row["raw_cell_id"] is not None:
        result["ramp"] = ramp_summary(session, parameters)
    for signal, field in (("vm", "vm_mV"), ("lfp", "lfp_uV")):
        if not row.get("include_" + signal):
            continue
        if signal not in reference["signals"] and row.get("_analysis_category") != "movement":
            raise ValueError(f"Select {signal.upper()} in the linked infusion reference as well")
        raw = np.asarray(ws[field], float)
        if signal == "vm":
            values, ap = _cached_subthreshold_vm(raw, fs, row, cancel, cache=cache)
            peaks, filter_info = ap["peak_indices"], {}
        else:
            try:
                values, filter_info = _cached_filter_lfp(raw, fs, row, parameters, cancel, cache=cache)
            except ValueError as error:
                if row.get("_analysis_category") == "movement":
                    raise
                values = np.full(raw.shape, np.nan)
                filter_info = dict(enabled=parameters.lfp_filter_enabled, reason=str(error))
                result["issues"].append(dict(signal="lfp_voltage", reason=str(error)))
            peaks, ap = None, {}
        if row.get("_analysis_category") == "movement":
            processed[signal] = values
            continue
        bounds = {"followup": span}
        use_ap_removed = signal == "vm" and bool(parameters.vm_power_remove_ap)
        spectral_input = values if use_ap_removed else raw
        ap_cache_key = (
            ("ap_removed", str(row.get("cell_type", "")), tuple(sorted(asdict(parameters_for_row(row)).items())))
            if use_ap_removed else "recorded"
        )
        stft_key = (
            rev_key, signal, ap_cache_key,
            float(parameters.spectral_window_s), float(parameters.spectral_step_s),
            float(-offset), float(fs),
        ) if cache is not None else None
        spectrum = spectral_series(spectral_input, fs, -offset, [], bounds, parameters, cancel, signal,
                                   cache=cache, cache_key=stft_key)
        spectrum.update(
            input_signal="ap_removed" if use_ap_removed else "recorded",
            ap_removal_applied=use_ap_removed,
            lfp_filter_applied=False,
            temporal_smoothing="none",
        )
        raw_power = power_series(spectrum, parameters)
        raw_summary = window_summary(spectral_input, fs, span, parameters.min_coverage)
        if raw_summary["reason"]:
            spectrum["followup_psd"][:] = np.nan
            spectrum["followup_power"] = spectrum["followup_comparison_power"] = np.nan
            spectrum["followup_spectral_reason"] = spectrum["followup_comparison_reason"] = raw_summary["reason"]
        summary = window_summary(values, fs, span, parameters.min_coverage)
        moving = moving_windows(values, fs, -offset, [], spectrum, parameters,
            raw if signal == "vm" else None, peaks,
            merged_ranges(result["qc_exclusions"].get("intervals", []), signal), cancel)
        source = reference["signals"][signal]["moving"]
        moving.update({k: v for k, v in source.items() if k.startswith("baseline_")})
        moving["baseline_reference_session_id"] = reference["metadata"]["session_id"]
        for metric in ("mean",):
            moving["baseline_" + metric] = source["baseline_" + metric]
            moving["baseline_" + metric + "_reason"] = source["baseline_" + metric + "_reason"]
            moving[metric + "_delta"] = moving[metric] - source["baseline_" + metric]
            moving[metric + "_delta_reason"] = [
                "Baseline: " + moving["baseline_" + metric + "_reason"]
                if moving["baseline_" + metric + "_reason"] else reason
                for reason in moving[metric + "_reason"]]
        bins = None
        if signal == "vm":
            bins = interval_bins(values, fs, -offset, [], spectrum, parameters, raw, peaks, cancel, include_power=False)
            reference_bins = reference["signals"][signal]["bins"]
            bins.update({k: v for k, v in reference_bins.items() if k.startswith("baseline_")})
            bins["baseline_reference_session_id"] = reference["metadata"]["session_id"]
            for metric in ("mean", "firing_rate"):
                for suffix in ("", "_reason"):
                    bins["baseline_"+metric+suffix] = reference_bins["baseline_"+metric+suffix]
                bins[metric+"_delta"] = bins[metric]-bins["baseline_"+metric]
                bins[metric+"_delta_reason"] = ["Baseline: "+bins["baseline_"+metric+"_reason"]
                    if bins["baseline_"+metric+"_reason"] else reason for reason in bins[metric+"_reason"]]
        spectrum.pop("bin_psd")
        result["signals"][signal] = dict(windows=bounds, followup=summary, spectrum=spectrum,
            power_series=raw_power, moving=moving, bins=bins, filter=filter_info, ap_removal=ap)
        if signal == "vm":
            ref_intervals = np.asarray(reference.get("infusion_intervals_s", []), dtype=float)
            infusion_dur = float(ref_intervals[-1, 1]) if len(ref_intervals) else 0.0
            result["signals"][signal]["post_infusion_interval"] = post_infusion_recording_interval(
                raw, fs, offset, infusion_dur
            )
        processed[signal] = values
    if row.get("include_movement"):
        result["movement"] = analyze_movement(session, row, movement_parameters or MovementParameters(),
            parameters, processed, row.get("movement_reviews", {}), cancel, reference_session,
            movement_group_parameters=movement_group_parameters, cache=cache)
    return result


def mean_finite(values, axis=0):
    values = np.asarray(values, float)
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.where(np.isfinite(values), values, 0.).sum(axis=axis), count,
                     out=np.full(np.shape(count), np.nan), where=count > 0)


def paired_statistics(pairs, descriptive=False):
    pairs = np.asarray(pairs, float).reshape(-1, 2)
    pairs = pairs[np.isfinite(pairs).all(axis=1)]
    count = len(pairs)
    delta = pairs[:, 1]-pairs[:, 0]
    sem = np.std(pairs, axis=0, ddof=1)/np.sqrt(count) if count > 1 else np.full(2, np.nan)
    result = dict(n=count, mean=np.mean(pairs, axis=0) if count else np.full(2, np.nan), sem=sem,
        delta_mean=float(np.mean(delta)) if count else np.nan,
        delta_sem=float(np.std(delta, ddof=1)/np.sqrt(count)) if count > 1 else np.nan,
        p_value=np.nan, test="two-sided paired Wilcoxon", test_status="Insufficient pairs (need at least 2)")
    if descriptive:
        result.update(test="descriptive", test_status="Descriptive summary; no inferential test")
    elif count >= 2:
        result.update(p_value=1. if np.all(delta == 0) else float(wilcoxon(pairs[:, 0], pairs[:, 1], alternative="two-sided").pvalue),
                      test_status="All paired differences are zero" if np.all(delta == 0) else "ok")
    return result


def build_bin_groups(units, signal):
    """Metric-specific repeat means, followed by equally weighted unit summaries."""
    members = [r for repeats in units.values() for r in repeats if r["signals"][signal].get("bins") is not None]
    if not members:
        return {}
    duration = members[0]["signals"][signal]["bins"]["interval_s"]
    observed = np.concatenate([r["signals"][signal]["bins"]["start_s"] for r in members])
    starts = np.arange(round(observed.min()/duration), round(observed.max()/duration)+1)*duration
    if any(r["signals"][signal]["bins"]["interval_s"] != duration for r in members):
        raise ValueError("Cannot group different interval durations")
    absolute_metrics = tuple(name for name in ("mean", "power", "firing_rate")
                             if any(name in r["signals"][signal]["bins"] for r in members))
    metrics = absolute_metrics + tuple(m+"_delta" for m in absolute_metrics)
    results = []
    for unit, repeats in sorted(units.items()):
        item = dict(unit=list(unit), metrics={}, mouse_id=unit[0])
        if signal == "lfp":
            item.update(trial_fields(repeats[0]["metadata"]))
        for metric in metrics:
            values, shades = [], []
            for record in repeats:
                bins = record["signals"][signal].get("bins")
                if bins is None:
                    continue
                positions = np.searchsorted(starts, bins["start_s"])
                value, shade = np.full(len(starts), np.nan), np.full(len(starts), np.nan)
                # Historical absolute-only results must never masquerade as differences.
                measurement = bins.get(metric, np.full(len(positions), np.nan))
                value[positions] = measurement
                shade[positions] = np.where(np.isfinite(measurement), bins["infusion_fraction"], np.nan)
                values.append(value)
                shades.append(shade)
            if not values:
                values = [np.full(len(starts), np.nan)]
                shades = [np.full(len(starts), np.nan)]
            item["metrics"][metric] = dict(values=mean_finite(values),
                contributing_recordings=np.isfinite(values).sum(axis=0), infusion_fraction=mean_finite(shades))
        results.append(item)
    summary = {}
    for metric in metrics:
        values = np.asarray([u["metrics"][metric]["values"] for u in results])
        count = np.isfinite(values).sum(axis=0)
        mean = mean_finite(values)
        squared = np.where(np.isfinite(values), (values-mean)**2, 0.).sum(axis=0)
        sem = np.sqrt(np.divide(squared, count*(count-1), out=np.full(len(starts), np.nan), where=count > 1))
        mouse_count = contributing_mice([u["unit"] for u in results], np.isfinite(values))
        summary[metric] = dict(mean=mean, sem=sem, contributing_units=count, contributing_mice=mouse_count,
            infusion_fraction=mean_finite([u["metrics"][metric]["infusion_fraction"] for u in results]))
    first = members[0]["signals"][signal]["bins"]
    return dict(start_s=starts, end_s=starts+duration, time_s=starts+duration/2, interval_s=duration, units=results, metrics=summary,
                **{k: first[k] for k in ("power_low_hz", "power_high_hz") if k in first})


def build_moving_groups(units, signal):
    """Align centered moving windows and weight repeats before biological units."""
    members = [r for repeats in units.values() for r in repeats if "moving" in r["signals"][signal]]
    if not members:
        return {}
    first = members[0]["signals"][signal]["moving"]
    width, step = first["window_s"], first["step_s"]
    if any((r["signals"][signal]["moving"]["window_s"], r["signals"][signal]["moving"]["step_s"]) != (width, step)
           for r in members):
        raise ValueError("Cannot group different moving window settings")
    times = np.unique(np.concatenate([r["signals"][signal]["moving"]["time_s"] for r in members]))
    absolute_metrics = ("mean",)
    metrics = absolute_metrics + tuple(name+"_delta" for name in absolute_metrics)
    results = []
    for unit, repeats in sorted(units.items()):
        item = dict(unit=list(unit), metrics={}, mouse_id=unit[0])
        if signal == "lfp":
            item.update(trial_fields(repeats[0]["metadata"]))
        for metric in metrics:
            values, shades = [], []
            for record in repeats:
                moving = record["signals"][signal].get("moving")
                if moving is None:
                    continue
                positions = np.searchsorted(times, moving["time_s"])
                value, shade = np.full(len(times), np.nan), np.full(len(times), np.nan)
                measurement = moving.get(metric, np.full(len(positions), np.nan))
                value[positions] = measurement
                shade[positions] = np.where(np.isfinite(measurement), moving["infusion_fraction"], np.nan)
                values.append(value)
                shades.append(shade)
            if not values:
                values = [np.full(len(times), np.nan)]
                shades = [np.full(len(times), np.nan)]
            item["metrics"][metric] = dict(values=mean_finite(values),
                contributing_recordings=np.isfinite(values).sum(axis=0), infusion_fraction=mean_finite(shades))
        results.append(item)
    summary = {}
    for metric in metrics:
        values = np.asarray([unit["metrics"][metric]["values"] for unit in results])
        count = np.isfinite(values).sum(axis=0)
        mean = mean_finite(values)
        squared = np.where(np.isfinite(values), (values-mean)**2, 0.).sum(axis=0)
        sem = np.sqrt(np.divide(squared, count*(count-1), out=np.full(len(times), np.nan), where=count > 1))
        mouse_count = contributing_mice([u["unit"] for u in results], np.isfinite(values))
        summary[metric] = dict(mean=mean, sem=sem, contributing_units=count, contributing_mice=mouse_count,
            infusion_fraction=mean_finite([unit["metrics"][metric]["infusion_fraction"] for unit in results]))
    return dict(start_s=times-width/2, end_s=times+width/2, time_s=times,
                window_s=width, step_s=step, units=results, metrics=summary)


def build_groups(records, group_exclusions=None):
    """Weight Vm cells equally; retain one first LFP trial per mouse/condition."""
    exclusions = GroupExclusions.from_value(group_exclusions)
    lfp_members = {id(r) for r in lfp_group_records(records, exclusions)}
    grouped = defaultdict(list)
    for record in records:
        if record.get("linked_followup"):
            continue
        meta = record["metadata"]
        for signal in record["signals"]:
            if not exclusions.includes(meta, signal) or not has_valid_group_metadata(meta, signal):
                continue
            if signal == "lfp" and id(record) not in lfp_members:
                continue
            for region in group_regions(meta, signal):
                group_key = (signal, meta["treatment"], meta["dose_mg_kg"], region,
                             meta["cell_type"] if signal == "vm" else "")
                grouped[group_key].append(record)
    groups = []
    for key, members in sorted(grouped.items()):
        signal = key[0]
        units = defaultdict(list)
        for record in members:
            meta = record["metadata"]
            unit = group_unit(meta, signal)
            if signal == "lfp" and unit in units:
                raise ValueError(f"Duplicate LFP trial: {trial_fields(meta)['trial_label']}")
            units[unit].append(record)
        all_times = [r["signals"][signal]["spectrum"]["time_s"] for r in members]
        times = np.unique(np.concatenate(all_times))
        unit_results = []
        first_spec = members[0]["signals"][signal]["spectrum"]
        first_ap_removed = bool(first_spec.get("ap_removal_applied", False))
        for unit, repeats in sorted(units.items()):
            matrices, shades, mean_pairs, sd_pairs, power_pairs, pre_psd, post_psd = [], [], [], [], [], [], []
            frequency = first_spec["frequency_hz"]
            for record in repeats:
                item = record["signals"][signal]
                spec = item["spectrum"]
                if not np.array_equal(spec["frequency_hz"], frequency):
                    raise ValueError("Cannot group spectra calculated with different frequency grids")
                if bool(spec.get("ap_removal_applied", False)) != first_ap_removed:
                    raise ValueError("Cannot group spectra with different Vm AP-removal settings")
                matrix = np.full((len(frequency), len(times)), np.nan)
                shade = np.full(len(times), np.nan)
                index = np.searchsorted(times, spec["time_s"])
                matrix[:, index] = spec["psd"]
                shade[index] = np.where(np.isfinite(spec["psd"]).all(axis=0), spec["infusion_fraction"], np.nan)
                matrices.append(matrix)
                shades.append(shade)
                vm_pair = [item["windows"][p]["mean"] for p in ("pre", "post")]
                if np.isfinite(vm_pair).all():
                    mean_pairs.append(vm_pair)
                sd_pair = [item.get("sd_windows", item["windows"])[p]["sd"] for p in ("pre", "post")]
                if np.isfinite(sd_pair).all():
                    sd_pairs.append(sd_pair)
                power_pair = [spec[p+"_power"] for p in ("pre", "post")]
                if np.isfinite(power_pair).all():
                    power_pairs.append(power_pair)
                pre_psd.append(spec["pre_psd"])
                post_psd.append(spec["post_psd"])
            unit_results.append(dict(unit=list(unit), mouse_id=unit[0], recordings=len(repeats),
                mean_pair=np.mean(mean_pairs, axis=0) if mean_pairs else np.full(2, np.nan),
                sd_pair=np.mean(sd_pairs, axis=0) if sd_pairs else np.full(2, np.nan),
                power_pair=np.mean(power_pairs, axis=0) if power_pairs else np.full(2, np.nan),
                paired_recordings=dict(mean=len(mean_pairs), sd=len(sd_pairs), power=len(power_pairs)),
                pre_psd=mean_finite(pre_psd) if pre_psd else np.full(len(frequency), np.nan),
                post_psd=mean_finite(post_psd) if post_psd else np.full(len(frequency), np.nan),
                psd=mean_finite(matrices), infusion_fraction=mean_finite(shades)))
        if signal == "lfp":
            for item, (_, repeats) in zip(unit_results, sorted(units.items())):
                item.update(trial_fields(repeats[0]["metadata"]))
        psds = np.asarray([u["psd"] for u in unit_results])
        groups.append(dict(signal=signal, treatment=key[1], dose_mg_kg=key[2], region=key[3], cell_type=key[4],
            moving=build_moving_groups(units, signal), power_series=build_power_groups(units, signal),
            bins=build_bin_groups(units, signal) if signal == "vm" else {},
            unit_type=unit_type(signal), units=unit_results,
            mouse_count=len({u["mouse_id"] for u in unit_results}),
            frequency_hz=frequency.copy(), time_s=times, psd=mean_finite(psds),
            step_s=members[0]["signals"][signal]["spectrum"]["step_s"],
            contributing_units=np.isfinite(psds).all(axis=1).sum(axis=0),
            contributing_mice=contributing_mice([u["unit"] for u in unit_results], np.isfinite(psds).all(axis=1)),
            infusion_fraction=mean_finite([u["infusion_fraction"] for u in unit_results]),
            pre_psd=mean_finite([u["pre_psd"] for u in unit_results]),
            post_psd=mean_finite([u["post_psd"] for u in unit_results]),
            mean_statistics=paired_statistics([u["mean_pair"] for u in unit_results], descriptive=signal == "lfp"),
            sd_statistics=paired_statistics([u["sd_pair"] for u in unit_results], descriptive=signal == "lfp"),
            power_statistics=paired_statistics([u["power_pair"] for u in unit_results], descriptive=signal == "lfp")))
        group = groups[-1]
        for period in ("pre", "post"):
            matrix = np.asarray([u[period+"_psd"] for u in unit_results])
            finite = np.isfinite(matrix)
            count = finite.sum(axis=0)
            squared = np.where(finite, (matrix-group[period+"_psd"])**2, 0.).sum(axis=0)
            group[period+"_psd_sem"] = np.sqrt(np.divide(squared, count*(count-1),
                out=np.full(len(frequency), np.nan), where=count > 1))
            group[period+"_psd_n"] = count
            group[period+"_psd_mice"] = contributing_mice([u["unit"] for u in unit_results], finite)
        for unit_result, (_, repeats) in zip(unit_results, sorted(units.items())):
            absolute = []
            for record in repeats:
                spec = record["signals"][signal]["spectrum"]
                pair = [spec.get(p+"_comparison_power", np.nan) for p in ("pre", "post")]
                if np.isfinite(pair).all():
                    absolute.append(pair)
            unit_result["comparison_power_pair"] = np.mean(absolute, axis=0) if absolute else np.full(2, np.nan)
            unit_result["paired_recordings"]["comparison_power"] = len(absolute)
        group["comparison_power_statistics"] = paired_statistics([u["comparison_power_pair"] for u in unit_results], descriptive=signal == "lfp")
        group["power_normalization"] = "none"
        group.update(native_frequency_spacings_hz=np.unique([r["signals"][signal]["spectrum"].get("native_frequency_spacing_hz", 1/r["signals"][signal]["spectrum"]["window_s"]) for r in members]),
                     comparison_power_low_hz=first_spec.get("comparison_power_low_hz", 1.),
                     comparison_power_high_hz=first_spec.get("comparison_power_high_hz", 4.),
                     power_input_signal=first_spec.get("input_signal", "recorded"),
                     power_ap_removal_applied=first_ap_removed)
        if signal == "vm":
            # Later sweeps add observations on elapsed time, never another cell.
            interval_units = {unit: list(repeats) for unit, repeats in units.items()}
            identities = {(r["metadata"]["path"], r["metadata"]["raw_cell_id"], r["metadata"]["session_id"])
                          for r in members}
            for later in records:
                meta = later["metadata"]
                link = meta.get("baseline_reference", {})
                if (later.get("linked_followup") and "vm" in later["signals"] and
                    exclusions.includes(meta, "vm") and matches_group(meta, group) and
                    (meta["path"], meta["raw_cell_id"], link.get("session_id")) in identities):
                    interval_units[group_unit(meta, "vm")].append(later)
            group["bins"] = build_bin_groups(interval_units, "vm")
    return groups


def attach_followup_groups(groups, records, group_exclusions=None):
    """Add a third observation while retaining one row per biological unit."""
    exclusions = GroupExclusions.from_value(group_exclusions)
    sources = {(r["metadata"]["path"], r["metadata"]["raw_cell_id"], r["metadata"]["session_id"]): r
               for r in records if not r.get("linked_followup")}
    for group in groups:
        signal = group["signal"]
        if signal not in {"vm", "lfp"}:
            continue
        grouped = defaultdict(list)
        for later in records:
            if not later.get("linked_followup") or signal not in later["signals"]:
                continue
            meta = later["metadata"]
            if not exclusions.includes(meta, signal) or not matches_group(meta, group):
                continue
            link = meta["baseline_reference"]
            source = sources.get((meta["path"], meta["raw_cell_id"], link["session_id"]))
            if source is None or signal not in source["signals"]:
                continue
            unit = group_unit(source["metadata"], signal)
            if (not exclusions.includes(source["metadata"], signal)
                    or list(unit) not in [u["unit"] for u in group["units"]]):
                continue
            grouped[unit].append((source["signals"][signal], later["signals"][signal],
                                  link["elapsed_from_infusion_s"], meta["session_id"]))
        if not grouped:
            continue
        group["linked_timepoints"] = {}
        for metric in ("mean", "sd", "comparison_power"):
            values, units, offsets, sessions = [], [], [], []
            for unit, pairs in sorted(grouped.items()):
                rows = []
                for source, later, elapsed, session_id in pairs:
                    if metric == "comparison_power":
                        row = [source["spectrum"][p+"_comparison_power"] for p in ("pre", "post")]
                        row.append(later["spectrum"]["followup_comparison_power"])
                    elif metric == "sd":
                        row = [source["sd_windows"][p]["sd"] for p in ("pre", "post")]
                        row.append(later["followup"]["sd"])
                    else:
                        row = [source["windows"][p]["mean"] for p in ("pre", "post")]
                        row.append(later["followup"]["mean"])
                    rows.append(row)
                    offsets.append(float(elapsed))
                    sessions.append(session_id)
                values.append(mean_finite(rows))
                units.append(list(unit))
            matrix = np.asarray(values, float)
            count = np.isfinite(matrix).sum(axis=0)
            sem = np.asarray([np.std(matrix[np.isfinite(matrix[:, i]), i], ddof=1) / np.sqrt(count[i])
                              if count[i] > 1 else np.nan for i in range(3)])
            group["linked_timepoints"][metric] = dict(units=units, values=matrix,
                mean=mean_finite(matrix), sem=sem, n=count,
                mouse_count=contributing_mice(units, np.isfinite(matrix)),
                pre_post=paired_statistics(matrix[:, :2], descriptive=signal == "lfp"),
                pre_followup=paired_statistics(matrix[:, [0, 2]], descriptive=signal == "lfp"),
                elapsed_offsets_s=offsets, followup_sessions=sessions)


def _load_dataset_for_category(path, file_rows, section, cache=None):
    if load_dataset is not _DEFAULT_LOAD_DATASET:
        return load_dataset(path)
    if cache is None:
        keys = [(r["raw_cell_id"], r["session_id"]) for r in file_rows]
        return load_sessions_slice(path, keys, sections=section)
    dataset = {"metadata": {}, "cells": {}, "lfp_sessions": {}, "fp_sessions": {}}
    missing_keys = []
    accept_sections = (section, "movement") if section == "infusion" else (section,)
    for r in file_rows:
        rev_key = session_revision_key(r)
        sess = None
        for sec in accept_sections:
            sess = cache.get(cache.sessions, (rev_key, sec))
            if sess is not None:
                break
        if sess is None:
            missing_keys.append((r["raw_cell_id"], r["session_id"]))
            continue
        cid = None if r["raw_cell_id"] is None else str(r["raw_cell_id"])
        sid = str(r["session_id"])
        if cid is None:
            if sid in dataset["fp_sessions"] or "fiber_photometry" in sess:
                dataset["fp_sessions"][sid] = sess
            else:
                dataset["lfp_sessions"][sid] = sess
        else:
            dataset["cells"].setdefault(cid, {"metadata": {}, "sessions": {}})["sessions"][sid] = sess
            link = sess.get("metadata", {}).get("baseline_reference", {})
            if link.get("role") == "followup" and link.get("session_id"):
                ref_sid = str(link["session_id"])
                ref_row = dict(r, session_id=ref_sid)
                ref_rev = session_revision_key(ref_row)
                ref_sess = None
                for sec in accept_sections:
                    ref_sess = cache.get(cache.sessions, (ref_rev, sec))
                    if ref_sess is not None:
                        break
                if ref_sess is None:
                    missing_keys.append((r["raw_cell_id"], ref_sid))
                else:
                    dataset["cells"][cid]["sessions"][ref_sid] = ref_sess
    if missing_keys:
        sliced = load_sessions_slice(path, missing_keys, sections=section)
        dataset["metadata"] = sliced["metadata"]
        stamp_size = int(file_rows[0].get("file_size", 0) or 0)
        stamp_mtime = int(file_rows[0].get("file_mtime_ns", 0) or 0)
        for cid, cell in sliced.get("cells", {}).items():
            dataset["cells"].setdefault(cid, {"metadata": cell["metadata"], "sessions": {}})
            if cell.get("metadata"):
                dataset["cells"][cid]["metadata"] = cell["metadata"]
            for sid, sess in cell["sessions"].items():
                dataset["cells"][cid]["sessions"][sid] = sess
                srev = session_revision_key(dict(path=path, file_size=stamp_size, file_mtime_ns=stamp_mtime, raw_cell_id=cid, session_id=sid))
                cache.put(cache.sessions, (srev, section), sess)
        for bucket_name in ("lfp_sessions", "fp_sessions"):
            for sid, sess in sliced.get(bucket_name, {}).items():
                dataset[bucket_name][sid] = sess
                srev = session_revision_key(dict(path=path, file_size=stamp_size, file_mtime_ns=stamp_mtime, raw_cell_id=None, session_id=sid))
                cache.put(cache.sessions, (srev, section), sess)
    return dataset


def analyze_datasets(rows, parameters=None, log=lambda message: None, cancel=lambda: False,
                     movement_parameters=None, movement_group_parameters=None, analysis_category="all",
                     group_exclusions=None, ramp_exclusions=None, cache=None):
    if analysis_category not in {"all", "movement", "infusion", "intrinsic"}:
        raise ValueError("Unknown analysis category")
    parameters = parameters or GroupParameters()
    validation = parameters
    if analysis_category == "intrinsic":
        validation = GroupParameters(ramp_min_accepted_sweeps=parameters.ramp_min_accepted_sweeps,
                                     ramp_require_three=parameters.ramp_require_three)
    elif analysis_category == "movement":
        keys = ("pre_start_s", "pre_end_s", "post_start_s", "post_end_s", "followup_start_s", "followup_end_s",
                "min_coverage", "movement_interval_s", "lfp_filter_enabled", "lfp_low_hz", "lfp_high_hz")
        validation = GroupParameters(**{k: getattr(parameters, k) for k in keys})
    elif analysis_category == "infusion":
        validation = replace(parameters, ramp_min_accepted_sweeps=3, ramp_require_three=False, movement_interval_s=5.)
    validation.validate()
    try:
        parameters.validate()
    except ValueError:
        parameters = validation
    movement_parameters = movement_parameters or MovementParameters()
    movement_group_parameters = movement_group_parameters or MovementGroupParameters()
    if analysis_category in {"all", "movement"}:
        movement_parameters.validate()
        movement_group_parameters.validate()
    exclusions = GroupExclusions.from_value(group_exclusions)
    selected = validate_selection(category_selection_rows(rows, analysis_category))
    ramp_exclusions = RampGroupExclusions.from_value(ramp_exclusions)
    lfp_selection = select_lfp_trials(rows, exclusions) if analysis_category != "intrinsic" else []
    selected_lfp_ids = {item["trial_id"] for item in lfp_selection if item["included"]}
    for row in selected:
        row["lfp_group_selected"] = trial_fields(row)["trial_id"] in selected_lfp_ids
    for row in selected:
        check_source(row)
    for row in selected:
        if row.get("include_movement"):
            if analysis_category == "all" and not row.get("movement_reviews"):
                row["include_movement"] = False
                continue
            signature = review_signature(row, movement_parameters)
            reviews = row.get("movement_reviews", {})
            pending = [name for name in MOVEMENT_TYPES if reviews.get(name, {}).get("signature") != signature
                       or reviews[name].get("status") not in {"approved", "rejected"}]
            if pending:
                raise ValueError(f"Movement QC pending for {row['session_id']}: {', '.join(pending)}")
    by_path = defaultdict(list)
    for row in selected:
        by_path[row["path"]].append(row)
    slice_section = ("intrinsic" if analysis_category == "intrinsic"
                     else "movement" if analysis_category in {"movement", "all"}
                     else "infusion")
    records, skipped = [], []
    for path, file_rows in by_path.items():
        check_cancel(cancel)
        for row in file_rows:
            check_source(row)
        log(f"Loading saved numerical data: {path}")
        dataset = _load_dataset_for_category(path, file_rows, slice_section, cache=cache)
        selected_by_session = {(r["raw_cell_id"], r["session_id"]): r for r in file_rows}
        ordered_rows = sorted(file_rows, key=lambda r: bool(get_session(dataset, r["raw_cell_id"], r["session_id"])
            ["metadata"].get("baseline_reference", {}).get("role") == "followup"))
        reference_records = {}
        for row in ordered_rows:
            check_cancel(cancel)
            log(f"Analyzing {row['mouse_id']} / {row['session_id']}")
            session = get_session(dataset, row["raw_cell_id"], row["session_id"])
            try:
                link = session["metadata"].get("baseline_reference", {})
                if link.get("role") == "followup" and analysis_category != "intrinsic":
                    source_key = (row["raw_cell_id"], link["session_id"])
                    if source_key not in selected_by_session or source_key not in reference_records:
                        raise ValueError("Select the linked infusion reference from the same saved dataset")
                    record = analyze_followup(session, row, parameters, reference_records[source_key],
                        get_session(dataset, row["raw_cell_id"], link["session_id"]), movement_parameters, cancel,
                        movement_group_parameters=movement_group_parameters, cache=cache)
                else:
                    effective = (replace(parameters, pre_start_s=-60., pre_end_s=0.)
                                 if link.get("role") == "reference" else parameters)
                    record = analyze_recording(session, row, effective, cancel,
                                               movement_parameters=movement_parameters,
                                               movement_group_parameters=movement_group_parameters, cache=cache)
                    reference_records[(row["raw_cell_id"], row["session_id"])] = record
                records.append(record)
                for issue in record["issues"]:
                    log(f"{issue['signal']} / {row['session_id']}: {issue['reason']}")
                    skipped.append(dict(metadata=dict(row), **issue))
                if "ramp" in record and record["ramp"]["reason"]:
                    log(f"Ramp / {row['session_id']}: {record['ramp']['reason']}")
                for signal, item in record["signals"].items():
                    if item["filter"].get("enabled"):
                        info = item["filter"]
                        log(f"LFP filter / {row['session_id']}: {info['valid_samples_after']}/{info['valid_samples_before']} "
                            f"finite samples retained; {info['edge_guard_s']:g} s edge guards; {len(info['short_segments'])} short segments")
                    for period in (() if record.get("linked_followup") else ("pre", "post")):
                        reason = item["windows"][period]["reason"] or item["spectrum"][period+"_spectral_reason"]
                        if reason:
                            log(f"{signal.upper()} {period.upper()} / {row['session_id']}: {reason} "
                                f"(sample coverage {item['windows'][period]['coverage']:.1%})")
            except ValueError as error:
                log(f"Skipped: {error}")
                skipped.append(dict(metadata=dict(row), signal="continuous", reason=str(error)))
        del dataset
    check_cancel(cancel)
    groups = build_groups(records, exclusions)+build_ramp_groups(records, exclusions, ramp_exclusions)
    attach_followup_groups(groups, records, exclusions)
    movement_groups = build_movement_groups([r for r in records if not r.get("linked_followup")],
                                           movement_group_parameters, exclusions)
    attach_followup_movement_groups(movement_groups, records, movement_group_parameters.min_events_per_unit_period,
                                   exclusions)
    from .infusion_group_movement import build_movement_bin_groups
    return dict(analysis_category=analysis_category, parameters=asdict(parameters), movement_parameters=asdict(movement_parameters),
                movement_group_parameters=asdict(movement_group_parameters),
                selection=rows, records=records, skipped=skipped, lfp_trial_selection=lfp_selection,
                group_exclusions=asdict(exclusions), group_exclusion_audit=exclusion_audit(selected, exclusions),
                ramp_exclusions=asdict(ramp_exclusions),
                ramp_exclusion_audit=ramp_exclusion_audit(records, exclusions, ramp_exclusions),
                groups=groups,
                ramp_comparisons=build_ramp_comparisons(groups),
                movement_groups=movement_groups,
                movement_bin_groups=build_movement_bin_groups(records, exclusions),
                methods=dict(ds_grouping="DMS and DLS whole-cell records pooled within cells, then equal cell weights; original regional groups retained",
                    group_exclusions="Group-only: mice affect all signals; mouse/date/raw-cell exclusions affect Vm and ramps; individual records retained",
                    ramp_exclusions="Recording-period exclusions applied before pooling; Following uses its source PRE and saved later POST; complete pairs only",
                    ramp_comparison="Independent cell changes; matching region/type/timepoint; two-sided Mann–Whitney U, unadjusted; complete pairs only",
                    lfp_grouping="Earliest selected infusion trial per mouse/treatment/dose; no replacement for missing metrics; equal mouse means/SEM; descriptive statistics only",
                    sd="Within-window population SD, ddof=0; Vm repeats averaged within cells, LFP uses first trials",
                    movement=("Reviewed pre-infusion-reference onset z-score; PRE (pre-infusion) and "
                              + ("POST (final infusion offset to end of session)"
                                 if movement_group_parameters.post_mode == "post"
                                 else "user-editable Early (default 0-1.5 min) / Late (default 1.5 min-end) post-infusion")
                              + " event rates and complete, adjustable-baseline-subtracted event-aligned Vm/LFP epochs; first infusion per mouse/treatment (allowing first switched treatment) for interval rates"),
                    power_normalization=("Absolute PSD and power in mV²/Hz, mV² (Vm) and µV²/Hz, µV² (LFP); "
                                        + ("AP-removed Vm (applied per-recording AP removal)" if parameters.vm_power_remove_ap
                                           else "recorded Vm with APs retained")
                                        + " and unfiltered LFP; no temporal smoothing."),
                    moving="Centered overlapping windows from first infusion onset; full window bounds; metric-specific equal-unit means/SEM",
                    baseline="Selected PRE window per recording; differences calculated before repeat/unit averaging; original units",
                    sd_windows="Independent SD PRE relative to first onset / POST relative to final offset",
                    power_time_course="Independent Hann periodograms integrated over the selected band; no moving average or PRE subtraction",
                    firing_rate="Unique peaks from applied per-recording AP detection on finite original Vm segments / valid seconds; same detections as AP removal",
                    spectrum="Mean Hann modified periodograms; constant detrend; density; complete windows only",
                    overlap_fraction=parameters.overlap_fraction, nominal_frequency_spacing_hz=1/parameters.spectral_window_s,
                    frequency_alignment="Common 1/window_s bins; linear interpolation for band endpoints and native rounding only",
                    filter="Fourth-order Butterworth SOS forward/backward; edge guard 3/low_hz seconds",
                    ramp="Saved reviewed first-AP threshold current; not characterization step rheobase"))

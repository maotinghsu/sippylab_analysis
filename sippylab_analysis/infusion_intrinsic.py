"""Intrinsic measurements for the NEW infusion dataset, not the legacy runners.

Currents are calibrated recorded currents in pA. A step level is assigned to the
nearest 25 pA (within 5 pA); ramp rheobase uses the unrounded measured current.
All sample windows are half-open [start, stop), at the file's actual sample rate.
"""
from pathlib import Path
import re

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from .pywavesurfer.ws import loadDataFile
from .ephys_processing import (ws_channel_factors, Intrinsic_property_analyzer,
                               remove_aps_and_interpolate_legacy)
from .infusion_signals import RECORDING_MODES, waveform_sample_count

MSN_TYPES = {"msn", "d1", "d2", "undetermined msn"}
MSN_LEVELS_PA = np.arange(-200, 0, 25, dtype=float)


def scalar(value):
    value = np.asarray(value).reshape(-1)[0]
    return value.decode() if isinstance(value, bytes) else value.item() if hasattr(value, "item") else value


def source_identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def recording_ids(path):
    """Keep the mouse and RAW cell number embedded in the acquisition filename."""
    match = re.fullmatch(r"([^_]+)_(\d+)_(.+)", Path(path).stem)
    if not match:
        raise ValueError(f"Expected MouseID_CellID_Recording.h5: {path}")
    return match[1], match[2], Path(path).stem


def stimulus_window(header, kind):
    candidates = set()
    for stimulus in header.get("StimulusLibrary", {}).get("Stimuli", {}).values():
        if not isinstance(stimulus, dict):
            continue
        delegate = stimulus.get("Delegate", {})
        if str(scalar(delegate.get("TypeString", [""]))).lower() == kind.lower():
            try:
                start = float(scalar(delegate["Delay"]))
                candidates.add((start, start + float(scalar(delegate["Duration"]))))
            except (ValueError, KeyError):
                continue
    return next(iter(candidates)) if len(candidates) == 1 else None


def behavior_channels(header, analog, recording_mode):
    """Resolve configured channel identities before indexing active scan rows.

    The user's channels 1/2/3/4 mean Cell/LFP/Harp/Syringe in WaveSurfer, NOT
    DAQ terminals AI0/1/2/3: the example actually uses AI0/2/19/17. Prefer
    explicit recorded names. For older unnamed four-input headers, retain the
    confirmed configured order, including inactive entries. A reduced header
    must identify its remaining roles by name; never guess from shifted rows.
    """
    if recording_mode not in RECORDING_MODES:
        raise ValueError(f"Unknown recording type: {recording_mode}")
    units = [str(scalar([unit])) for unit in np.asarray(header["AIChannelUnits"]).ravel()]
    scales = np.asarray(header.get("AIChannelScales", []), dtype=float).ravel()
    active = np.asarray(header.get("IsAIChannelActive", np.ones(len(units)))).ravel().astype(bool)
    names = [str(scalar([name])).strip() for name in np.asarray(header.get("AIChannelNames", [""] * len(units))).ravel()]
    devices = [str(scalar([name])) for name in np.asarray(header.get("AIChannelDeviceNames", [""] * len(units))).ravel()]
    terminals = header.get("AIChannelTerminalIDs")
    if any(len(values) != len(units) for values in (scales, active, names, devices)):
        raise ValueError("Incomplete WaveSurfer channel units/scales/active-input metadata")
    if terminals is not None:
        terminals = np.asarray(terminals).ravel()
        if len(terminals) != len(units) or not np.isfinite(terminals).all() or not np.equal(terminals, np.rint(terminals)).all():
            raise ValueError("WaveSurfer terminal IDs must be finite integers, one per configured input")
        terminals = terminals.astype(int)
        identities = [(devices[index], int(terminals[index])) for index in np.flatnonzero(active)]
        if len(set(identities)) != len(identities):
            raise ValueError("Ambiguous WaveSurfer terminal IDs: duplicate active input on the same device")
    if analog.ndim != 2 or analog.shape[0] != int(active.sum()):
        raise ValueError("Acquired analog rows do not match active WaveSurfer inputs")
    rows = {index: row for row, index in enumerate(np.flatnonzero(active))}
    required = {"lfp_uV": 1, "do3_sync_V": 2, "do2_syringe_V": 3}
    if recording_mode == "vm_lfp":
        required = dict(vm_mV=0, **required)
    aliases = {"vm_mV": {"cell", "vm"}, "lfp_uV": {"lfp"},
               "do3_sync_V": {"harp", "do3"}, "do2_syringe_V": {"syringe", "do2"}}
    named_indices = {}
    for field in required:
        matches = [index for index, name in enumerate(names) if name.casefold() in aliases[field]]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous WaveSurfer channel names for {field}")
        if matches:
            named_indices[field] = matches[0]
    if len(named_indices) == len(required):
        indices, mapping_source = named_indices, "recorded_channel_names"
    else:
        # Positional fallback is safe only for the original full configured list.
        if len(units) < 4:
            missing = next(field for field in required if field not in named_indices)
            raise ValueError(f"Missing required WaveSurfer channel {required[missing] + 1} ({missing}); "
                             "a reduced header must name LFP, Harp/DO3 and Syringe/DO2 explicitly")
        if any(index != required[field] for field, index in named_indices.items()):
            raise ValueError("Incomplete channel names conflict with the configured Cell/LFP/Harp/Syringe order")
        indices, mapping_source = required, "configured_channel_order"
    values, provenance = {}, {}
    for field, index in indices.items():
        if index not in rows:
            raise ValueError(f"Missing required WaveSurfer channel {index + 1} ({field}): input is disabled")
        row = rows[index]
        unit, scale = units[index], scales[index]
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Channel {index + 1}: invalid calibration scale")
        if field in ("do3_sync_V", "do2_syringe_V"):
            if unit != "V":
                raise ValueError(f"Channel {index + 1} ({field}) must be volts")
            factor = 1.
        else:
            if unit.strip().lower() not in {"v", "mv", "uv", "µv"}:
                raise ValueError(f"Channel {index + 1} ({field}): unsupported physical voltage unit {unit!r}")
            selected = dict(AIChannelNames=["LFP" if field == "lfp_uV" else "Cell"],
                            AIChannelUnits=[unit], AIChannelScales=[scale])
            factor = ws_channel_factors({"header": selected})["lfp_to_uV" if field == "lfp_uV" else "vm_to_mV"]
        values[field] = analog[row] * factor
        provenance[field] = dict(channel=index + 1, channel_name=names[index], acquired_row=row,
                                 terminal_id=int(terminals[index]) if terminals is not None else None,
                                 device_name=devices[index], mapping_source=mapping_source, native_unit=unit,
                                 native_scale=float(scale), conversion_factor=float(factor))
    values.update(recording_mode=recording_mode)
    return values, provenance


def read_recording(path, kind, window_s=None, *, recording_mode="vm_lfp"):
    """Read calibrated native units; never apply an ADC conversion twice.

    kind: characterization, ramp, optopatch, or behavior. Ambiguous/missing ramp
    metadata requires an explicit interval instead of silently assuming 0.5–1 s.
    For behavior, recording_mode='lfp_only' omits Vm entirely and resolves the
    LFP/TTL inputs from configured channel metadata, including disabled inputs.
    """
    if recording_mode not in RECORDING_MODES or (kind != "behavior" and recording_mode != "vm_lfp"):
        raise ValueError("LFP-only recording type applies only to behavior recordings")
    before = source_identity(path)
    data = loadDataFile(str(path), format_string="double")
    header = data.pop("header")
    fs = float(scalar(header["AcquisitionSampleRate"]))
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid WaveSurfer acquisition sample rate")
    factors = ws_channel_factors({"header": header}) if kind != "behavior" else None
    active = np.asarray(header.get("IsAIChannelActive", [])).ravel().astype(bool)
    units = np.asarray(header["AIChannelUnits"]).ravel()
    if len(active) == len(units):
        units = units[active]
    units = [str(scalar([unit])) for unit in units]
    if kind in {"ramp", "characterization"}:
        inferred = stimulus_window(header, "Ramp" if kind == "ramp" else "SquarePulse")
        interval = tuple(window_s) if window_s is not None else inferred
        if interval is None:
            raise ValueError(f"{Path(path).name}: no unambiguous {kind} window. Enter start/end seconds explicitly.")
        if len(units) < 2 or units[1] not in {"pA", "nA", "uA", "A"}:
            raise ValueError("Current channel 2 needs physical pA/nA/uA/A units; no uncalibrated voltage fallback.")
        current_factor = {"pA": 1., "nA": 1000., "uA": 1e6, "A": 1e12}[units[1]]
    else:
        interval = None
    sweeps = {}
    for name, sweep in sorted(data.items()):
        if not name.startswith("sweep_"):
            continue
        analog = np.asarray(sweep["analogScans"], dtype=float)
        if kind == "behavior":
            entry, channel_map = behavior_channels(header, analog, recording_mode)
            entry.update(sampling_rate_hz=fs,
                acquisition_timestamp=float(scalar(sweep.get("timestamp", [np.nan]))),
                provenance=dict(source=before, sweep_id=name, native_channel_units=units, channel_map=channel_map))
            waveform_sample_count(entry)
            sweeps[name] = entry
            continue
        expected = 2
        if analog.ndim != 2 or analog.shape[0] < expected:
            raise ValueError(f"{name}: expected at least {expected} acquired channels")
        entry = dict(sampling_rate_hz=fs, vm_mV=analog[0] * factors["vm_to_mV"],
                     acquisition_timestamp=float(scalar(sweep.get("timestamp", [np.nan]))),
                     provenance=dict(source=before, sweep_id=name, native_channel_units=units))
        if interval is not None:
            entry.update(current_pA=analog[1] * current_factor,
                         injection_window_s=np.asarray(interval),
                         window_source="user" if window_s is not None else "stimulus_metadata")
        else:
            if units[1] != "V":
                raise ValueError("Optopatch channel 2 must be recorded optical stimulation in volts")
            entry["optical_stimulation"] = dict(voltage_V=analog[1])
        sweeps[name] = entry
    if not sweeps or source_identity(path) != before:
        raise ValueError("No sweeps, or source changed while reading")
    return dict(source=before, kind=kind, sweeps=sweeps,
                clock_at_run_start=header.get("ClockAtRunStart", np.array([])))


def injection_samples(sweep, baseline=False):
    fs = sweep["sampling_rate_hz"]
    start, stop = np.rint(np.asarray(sweep["injection_window_s"]) * fs).astype(int)
    first = start - round(.5 * fs) if baseline else start
    if first < 0 or stop > len(sweep["vm_mV"]) or stop <= start:
        raise ValueError("Incomplete injection/baseline window")
    return first, start, stop


def step_level(sweep):
    first, start, stop = injection_samples(sweep, baseline=True)
    current = sweep["current_pA"]
    measured_step = float(np.median(current[start:stop]) - np.median(current[first:start]))
    nominal_step = float(25 * np.rint(measured_step / 25))
    if not np.isfinite(measured_step) or abs(measured_step - nominal_step) > 5:
        raise ValueError("Measured current is not within 5 pA of a 25 pA step")
    return nominal_step, measured_step


def legacy_step_properties(sweep, level, cell_type):
    """Keep the old rest/sag/selected-step definitions, with actual sweep fs.

    The old CIN cleaner returns an array for a no-AP sweep and a tuple otherwise;
    handle both without changing the legacy helper used by previous runners.
    """
    _, start, stop = injection_samples(sweep, baseline=True)
    vm = sweep["vm_mV"]
    fs = sweep["sampling_rate_hz"]
    if cell_type == "CIN":
        cleaned = remove_aps_and_interpolate_legacy(vm, sampling_rate=fs, peak_height=0, dvdt_threshold=20)
        vm = cleaned[0] if isinstance(cleaned, tuple) else cleaned
    nominal = np.zeros(len(vm))
    nominal[start:stop] = level
    return Intrinsic_property_analyzer(vm, nominal, sampling_rate=fs,
                                      celltype="Other", selected_current_pA=level)


def legacy_selected_level(sweeps, requested):
    """Retain the previous -200 pA fallback only when the requested step is absent."""
    available = set()
    for sweep in sweeps.values():
        try:
            available.add(step_level(sweep)[0])
        except ValueError:
            continue
    return float(requested if requested in available or -200 not in available else -200)


def membrane_resistance(sweeps, cell_type, decisions=None, selected_current_pA=-200):
    """MSN: equal weight per available level, NOT per sweep or a pooled V–I fit."""
    decisions = decisions or {}
    msn = cell_type.strip().lower() in MSN_TYPES
    levels = MSN_LEVELS_PA if msn else np.asarray([legacy_selected_level(sweeps, selected_current_pA)])
    results = {}
    non_msn_used = False
    for key, sweep in sweeps.items():
        decision = decisions.get(key, {})
        result = dict(accepted=False, exclusion_reason="", resistance_MOhm=np.nan,
                      current_level_pA=np.nan, QC_decision=decision)
        try:
            first, start, stop = injection_samples(sweep, baseline=True)
            if not np.isclose((stop - start) / sweep["sampling_rate_hz"], .5):
                raise ValueError("Resistance requires the full 500 ms injection")
            level, measured = step_level(sweep)
            result.update(current_level_pA=level, measured_step_pA=measured,
                          baseline_samples=np.asarray([first, start]), injection_samples=np.asarray([start, stop]))
            if level not in levels:
                raise ValueError("Outside selected resistance levels")
            if not decision.get("accepted", True):
                raise ValueError(decision.get("reason") or "Rejected in QC")
            vm = sweep["vm_mV"]
            if not np.isfinite(vm[first:stop]).all():
                raise ValueError("Nonfinite Vm in baseline/injection")
            baseline_mean = float(np.mean(vm[first:start]))
            injection_mean = float(np.mean(vm[start:stop]))
            # mV / pA -> GOhm; multiply by 1000 for MOhm.
            resistance = 1000 * (injection_mean - baseline_mean) / level
            if not msn:
                if non_msn_used:
                    raise ValueError("Legacy selected-step method uses first accepted sweep only")
                if stop == len(vm):
                    raise ValueError("Legacy selected-step method requires a post-injection sample")
                _, resistance, _ = legacy_step_properties(sweep, level, cell_type)
                non_msn_used = True
            result.update(accepted=True, resistance_MOhm=float(resistance),
                          baseline_mean_mV=baseline_mean, injection_mean_mV=injection_mean)
        except ValueError as error:
            result["exclusion_reason"] = str(error)
        results[key] = result
    by_level = np.asarray([np.mean([r["resistance_MOhm"] for r in results.values()
                                   if r["accepted"] and r["current_level_pA"] == level])
                           if any(r["accepted"] and r["current_level_pA"] == level for r in results.values())
                           else np.nan for level in levels])
    valid = np.isfinite(by_level)
    return dict(mean_MOhm=float(np.mean(by_level[valid])) if valid.any() else np.nan,
                method="equal_level_mean_full_500ms" if msn else "legacy_selected_step",
                requested_selected_current_pA=selected_current_pA,
                current_levels_pA=levels.copy(), resistance_by_level_MOhm=by_level,
                valid_level_count=int(valid.sum()), expected_level_count=len(levels),
                accepted_sweep_count=sum(r["accepted"] for r in results.values()),
                rejected_sweep_count=sum(not r["accepted"] and r["exclusion_reason"] != "Outside selected resistance levels" for r in results.values()),
                outside_range_sweep_count=sum(r["exclusion_reason"] == "Outside selected resistance levels" for r in results.values()),
                missing_levels_pA=levels[~valid], per_sweep_results=results, QC_decisions=decisions)


def first_ap(sweep, dvdt_threshold=20., peak_height_mV=-15.):
    """First AP in the injection window, threshold on smoothed dV/dt (mV/ms).

    Peak search identifies an AP neighborhood; the saved current/voltage are at
    its threshold sample in the ORIGINAL traces, not at the peak or an average.
    """
    _, start, stop = injection_samples(sweep)
    fs = sweep["sampling_rate_hz"]
    vm = np.asarray(sweep["vm_mV"])
    if not np.isfinite(vm[start:stop]).all():
        raise ValueError("Nonfinite Vm in ramp window")
    radius = max(3, round(.005 * fs))
    smoothing = max(5, round(.00055 * fs))
    smoothing += smoothing % 2 == 0
    peaks, _ = find_peaks(vm, height=peak_height_mV, distance=max(1, round(.002 * fs)), prominence=10)
    for peak in peaks[(peaks >= start) & (peaks < stop)]:
        lo, hi = max(0, peak - radius), min(len(vm), peak + radius + 1)
        wave = vm[lo:hi]
        if len(wave) < smoothing:
            continue
        derivative = np.gradient(savgol_filter(wave, smoothing, 3), 1000 / fs)
        upstroke = int(np.argmax(derivative[:peak - lo + 1]))
        candidates = np.flatnonzero(derivative[:upstroke + 1] >= dvdt_threshold)
        if not len(candidates):
            continue
        threshold = lo + int(candidates[0])
        if not start <= threshold < stop:
            continue
        current = float(sweep["current_pA"][threshold])
        if not np.isfinite(current):
            raise ValueError("Nonfinite measured current at AP threshold")
        return dict(threshold_sample=threshold, threshold_time_s=threshold / fs,
                    threshold_vm_mV=float(vm[threshold]), rheobase_pA=current,
                    peak_sample=int(peak), peak_vm_mV=float(vm[peak]),
                    amplitude_mV=float(vm[peak] - vm[threshold]),
                    peak_upstroke_mV_ms=float(derivative[upstroke]),
                    peak_downstroke_mV_ms=float(np.min(derivative)), smoothing_samples=int(smoothing))
    raise ValueError("No AP meeting peak/prominence and dV/dt criteria in injection window")


def ramp_rheobase(sweeps, decisions=None, dvdt_threshold=20.):
    decisions = decisions or {}
    results = {}
    for key, sweep in sweeps.items():
        decision = decisions.get(key, {})
        threshold = float(decision.get("dvdt_threshold_mV_ms", dvdt_threshold))
        entry = dict(sweep, accepted=False, exclusion_reason="", rheobase_pA=np.nan,
                     threshold_sample=-1, threshold_vm_mV=np.nan, dvdt_threshold_mV_ms=threshold,
                     QC_decision=decision)
        try:
            if not np.isfinite(threshold) or threshold <= 0:
                raise ValueError("dV/dt threshold must be positive")
            entry.update(first_ap(sweep, threshold))
            entry["accepted"] = bool(decision.get("accepted", True))
            if not entry["accepted"]:
                entry["exclusion_reason"] = decision.get("reason") or "Rejected in QC"
        except ValueError as error:
            entry["exclusion_reason"] = str(error)
        results[key] = entry
    valid = [r["rheobase_pA"] for r in results.values() if r["accepted"]]
    return dict(mean_pA=float(np.mean(valid)) if valid else np.nan, valid_count=len(valid),
                expected_count=len(results), sweeps=results,
                method="first_AP_dVdt_threshold_measured_current_no_holding_subtraction")


def step_ap_properties(sweep, peaks, dvdt_threshold=20.):
    """Measure every detected step AP without crossing gaps or neighboring peaks."""
    _, start, stop = injection_samples(sweep)
    fs, vm = float(sweep["sampling_rate_hz"]), np.asarray(sweep["vm_mV"], float)
    radius = max(3, round(.005 * fs))
    smoothing = max(5, round(.00055 * fs))
    smoothing += smoothing % 2 == 0
    results = {}
    for index, peak in enumerate(peaks):
        peak = int(peak)
        left = max(start, int(peaks[index-1])+1 if index else start)
        right = min(stop, int(peaks[index+1]) if index+1 < len(peaks) else stop)
        lo, hi = max(left, peak-radius), min(right, peak+radius+1)
        entry = dict(peak_sample=peak, peak_time_s=peak/fs, peak_vm_mV=float(vm[peak]),
                     threshold_sample=-1, threshold_vm_mV=np.nan, amplitude_mV=np.nan,
                     halfwidth_ms=np.nan, half_rise_time_s=np.nan, half_fall_time_s=np.nan,
                     amplitude_reason="", halfwidth_reason="", dvdt_threshold_mV_ms=dvdt_threshold,
                     smoothing_samples=int(smoothing))
        results[str(index)] = entry
        wave = vm[lo:hi]
        if len(wave) < smoothing or not np.isfinite(wave).all():
            entry["amplitude_reason"] = entry["halfwidth_reason"] = "Incomplete/nonfinite AP neighborhood"
            continue
        derivative = np.gradient(savgol_filter(wave, smoothing, 3), 1000/fs)
        upstroke = int(np.argmax(derivative[:peak-lo+1]))
        candidates = np.flatnonzero(derivative[:upstroke+1] >= dvdt_threshold)
        if not len(candidates) or candidates[0] == 0:
            entry["amplitude_reason"] = entry["halfwidth_reason"] = "No complete AP threshold crossing"
            continue
        threshold = lo + int(candidates[0])
        amplitude = float(vm[peak]-vm[threshold])
        if amplitude <= 0 or threshold >= peak:
            entry["amplitude_reason"] = entry["halfwidth_reason"] = "No positive threshold-to-peak amplitude"
            continue
        entry.update(threshold_sample=threshold, threshold_vm_mV=float(vm[threshold]), amplitude_mV=amplitude)
        half = vm[threshold] + amplitude/2
        rise = np.flatnonzero((vm[threshold:peak] < half) & (vm[threshold+1:peak+1] >= half))
        # Stop at the first nonfinite sample; never search through a QC/data gap.
        tail = vm[peak:right]
        bad = np.flatnonzero(~np.isfinite(tail))
        if len(bad):
            tail = tail[:bad[0]]
        fall = np.flatnonzero((tail[:-1] >= half) & (tail[1:] < half))
        if not len(rise) or not len(fall):
            entry["halfwidth_reason"] = "Missing half-amplitude crossing before injection/neighbor/gap boundary"
            continue
        def crossing(i):
            return (i + (half-vm[i])/(vm[i+1]-vm[i]))/fs
        rising, falling = crossing(threshold+int(rise[-1])), crossing(peak+int(fall[0]))
        entry.update(half_rise_time_s=rising, half_fall_time_s=falling, halfwidth_ms=1000*(falling-rising))
    return results


def characterization(sweeps, cell_type, selected_current_pA=-200, peak_height_mV=-15.):
    """Per-sweep step F-I, resting/sag and AP properties, separate from ramps.

    Rest/sag retain the previous selected-step windows and convention. Step
    rheobase requires confirmation at the next 25 pA level; unavailable stays NaN.
    """
    if not np.isfinite(peak_height_mV):
        raise ValueError("Characterization AP peak height must be finite (mV)")
    selected_current_pA = legacy_selected_level(sweeps, selected_current_pA)
    rows, first_aps, detected, resting, sag = {}, {}, {}, np.nan, np.nan
    rest_found = False
    for key, sweep in sweeps.items():
        try:
            first, start, stop = injection_samples(sweep, baseline=True)
            level, measured = step_level(sweep)
        except ValueError:
            continue
        fs, vm = sweep["sampling_rate_hz"], sweep["vm_mV"]
        peaks, _ = find_peaks(vm[start:stop], height=peak_height_mV, distance=max(1, round(.002 * fs)))
        detected[key] = peaks + start
        rows[key] = dict(current_pA=level, measured_step_pA=measured,
                         spike_count=len(peaks), rate_Hz=len(peaks) / ((stop - start) / fs))
        if not rest_found and level == selected_current_pA and stop < len(vm):
            resting, _, sag = legacy_step_properties(sweep, level, cell_type)
            rest_found = True
        try:
            first_aps[key] = dict(first_ap(sweep, peak_height_mV=peak_height_mV), step_current_pA=level)
        except ValueError:
            pass
    firing = sorted({r["current_pA"] for r in rows.values() if r["spike_count"] and r["current_pA"] > 0})
    rheobase = next((i for i in firing if i + 25 in firing), np.nan)
    reason = "" if np.isfinite(rheobase) else "No firing level confirmed by APs at the next 25 pA level"
    per_sweep = {key: step_ap_properties(sweeps[key], detected[key])
                 for key, row in rows.items() if row["current_pA"] == rheobase}
    aps = [ap for sweep in per_sweep.values() for ap in sweep.values()]
    summary = dict(current_pA=rheobase, confirmation_current_pA=rheobase+25,
                   detected_ap_count=len(aps), sweep_count=len(per_sweep), per_sweep=per_sweep,
                   reason=reason, method="equal_AP_mean_at_confirmed_step_rheobase")
    for field in ("amplitude_mV", "halfwidth_ms"):
        valid = [ap[field] for ap in aps if np.isfinite(ap[field])]
        summary[field+"_mean"] = float(np.mean(valid)) if valid else np.nan
        summary[field+"_valid_count"] = len(valid)
    return dict(step_rheobase=dict(Rheobase_pA=rheobase, confirmation_current_pA=rheobase+25,
                                  reason=reason, method="consecutive_25pA_required"),
                resting_Vm=dict(value_mV=resting, selected_current_pA=selected_current_pA),
                sag=dict(value_mV=sag, selected_current_pA=selected_current_pA),
                AP_properties=first_aps, rheobase_AP_properties=summary, F_I_curve=rows,
                parameters=dict(peak_height_mV=float(peak_height_mV)))


def classify_optopatch(recordings, initial_type, genotype, eligibility="unknown",
                       decisions=None, delta_threshold_mV=5., ttl_threshold_V=1.):
    """Propose a type, never silently finalize it.

    Compute each file from its included sweeps, using finite paired Vm/TTL
    samples. TTL == 1 V belongs to neither state. Files vote by agreement, not
    by pooled duration. Eligibility is explicitly confirmed by the reviewer;
    a '+' somewhere in an arbitrary genotype string is not sufficient.
    """
    if eligibility not in {"positive", "negative", "unknown"}:
        raise ValueError("Genotype eligibility must be positive, negative or unknown")
    if not np.isfinite([delta_threshold_mV, ttl_threshold_V]).all():
        raise ValueError("Optopatch thresholds must be finite")
    genotype_text = genotype.strip() if isinstance(genotype, str) else ""
    genotype_known = bool(genotype_text) and genotype_text.lower() not in {"nan", "none", "unknown", "n/a"}
    typing_eligible = initial_type.strip().upper() == "MSN" and eligibility == "positive" and genotype_known
    decisions = decisions or {}
    results = {}
    for name, recording in recordings.items():
        counts = dict(on=0, off=0)
        sums = dict(on=0., off=0.)
        accepted_sweeps = []
        for key, sweep in recording["sweeps"].items():
            if not decisions.get(f"{name}__{key}", {}).get("accepted", True):
                continue
            accepted_sweeps.append(key)
            vm = np.asarray(sweep["vm_mV"], dtype=float)
            ttl = np.asarray(sweep["optical_stimulation"]["voltage_V"], dtype=float)
            if vm.ndim != 1 or ttl.shape != vm.shape:
                raise ValueError(f"{name}/{key}: optical TTL and Vm sample counts differ")
            finite = np.isfinite(vm) & np.isfinite(ttl)
            for state, mask in (("on", finite & (ttl > ttl_threshold_V)),
                                ("off", finite & (ttl < ttl_threshold_V))):
                counts[state] += int(mask.sum())
                sums[state] += float(vm[mask].sum())
        means = {state: sums[state] / counts[state] if counts[state] else np.nan
                 for state in counts}
        delta = means["on"] - means["off"]
        valid = bool(np.isfinite(delta))
        response_class = ("D2" if delta > delta_threshold_mV else "D1") if valid else None
        results[name] = dict(accepted=bool(accepted_sweeps), accepted_sweeps=accepted_sweeps,
                             on_sample_count=counts["on"], off_sample_count=counts["off"],
                             on_mean_mV=means["on"], off_mean_mV=means["off"], delta_mV=delta,
                             valid=valid, response_class_if_eligible=response_class,
                             proposed_type=response_class if typing_eligible else None,
                             reason="" if valid else "No finite light-on or light-off samples in included sweeps")
    accepted = [entry for entry in results.values() if entry["accepted"]]
    proposal = None
    if initial_type.strip().upper() != "MSN":
        status, proposal = "manual_type_preserved", initial_type
    elif eligibility == "unknown" or not genotype_known:
        status = "genotype_unavailable"
    elif eligibility == "negative":
        status, proposal = "negative_genotype", "Undetermined MSN"
    elif not accepted or any(not entry["valid"] for entry in accepted):
        status = "optical_data_unavailable"
    elif len({entry["proposed_type"] for entry in accepted}) != 1:
        status = "file_disagreement"
    else:
        status, proposal = "files_agree", accepted[0]["proposed_type"]
    return dict(initial_type=initial_type, genotype=genotype_text, genotype_eligibility=eligibility,
                delta_threshold_mV=float(delta_threshold_mV), ttl_threshold_V=float(ttl_threshold_V),
                method="per_file_mean_on_minus_mean_off_then_agreement",
                per_recording=results, status=status, proposed_type=proposal,
                requires_resolution=proposal is None)


def confirm_optopatch(classification, final_type, reason=""):
    """Keep manual non-MSN types intact; require a reason for manual resolution."""
    initial = classification["initial_type"]
    final_type, reason = final_type.strip(), reason.strip()
    if initial.upper() != "MSN" and final_type != initial:
        raise ValueError("An explicitly assigned cell type must be preserved during Optopatch")
    if initial.upper() == "MSN" and final_type not in {"D1", "D2", "Undetermined MSN"}:
        raise ValueError("Resolve this MSN as D1, D2 or Undetermined MSN")
    override = final_type != classification["proposed_type"]
    if (override or classification["requires_resolution"]) and not reason:
        raise ValueError("Enter a reason for the manual type override / unavailable or conflicting classification")
    return dict(classification, final_type=final_type, override=override,
                review_reason=reason, human_confirmed=True)

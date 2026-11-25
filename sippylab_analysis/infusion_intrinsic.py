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
from .infusion_signals import RECORDING_MODES, mode_from_channels, waveform_sample_count
from .infusion_fp import FPDemodParameters, canonical_fp_region, demodulate_fp_channel, check_cancel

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


def _read_h5_header_meta(handle):
    """Read WaveSurfer header channel metadata without loading analogScans."""
    h = handle["header"]
    fs = float(scalar(h["AcquisitionSampleRate"]))
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid WaveSurfer acquisition sample rate")
    units = [str(scalar([u])) for u in np.asarray(h["AIChannelUnits"]).ravel()]
    scales = np.asarray(h.get("AIChannelScales", []), dtype=float).ravel()
    active = np.asarray(h.get("IsAIChannelActive", np.ones(len(units)))).ravel().astype(bool)
    names = [str(scalar([n])).strip() for n in np.asarray(h.get("AIChannelNames", [""] * len(units))).ravel()]
    devices = [str(scalar([n])) for n in np.asarray(h.get("AIChannelDeviceNames", [""] * len(units))).ravel()]
    terminals = h.get("AIChannelTerminalIDs")
    if any(len(vals) != len(units) for vals in (scales, active, names, devices)):
        raise ValueError("Incomplete WaveSurfer channel units/scales/active-input metadata")
    if terminals is not None:
        terminals = np.asarray(terminals).ravel()
        if len(terminals) != len(units) or not np.isfinite(terminals).all() or not np.equal(terminals, np.rint(terminals)).all():
            raise ValueError("WaveSurfer terminal IDs must be finite integers, one per configured input")
        terminals = terminals.astype(int)
        identities = [(devices[index], int(terminals[index])) for index in np.flatnonzero(active)]
        if len(set(identities)) != len(identities):
            raise ValueError("Ambiguous WaveSurfer terminal IDs: duplicate active input on the same device")
    coefficients = np.asarray(h["AIScalingCoefficients"], dtype=float)
    if coefficients.ndim != 2:
        raise ValueError("Expected a two-dimensional AIScalingCoefficients table")
    clock = np.asarray(h["ClockAtRunStart"]) if "ClockAtRunStart" in h else np.array([])
    return dict(
        fs=fs, units=units, scales=scales, active=active, names=names,
        devices=devices, terminals=terminals, coefficients=coefficients, clock=clock,
    )


def _read_scaled_h5_channel(handle, meta, sweep_name, channel_index):
    """Stream-read and calibrate one WaveSurfer AI channel (0-based index) without loading all rows."""
    active_indices = np.flatnonzero(meta["active"]).tolist()
    if channel_index not in active_indices:
        raise ValueError(f"WaveSurfer channel {channel_index + 1} is missing or disabled")
    row = active_indices.index(channel_index)
    ds = handle[sweep_name]["analogScans"]
    shape = ds.shape
    n_active = len(active_indices)
    if len(shape) != 2 or n_active not in shape:
        raise ValueError(f"{sweep_name}: analogScans shape {shape} does not match active channels ({n_active})")
    channels_first = shape[0] == n_active
    counts = np.asarray(ds[row, :] if channels_first else ds[:, row], dtype=float)
    n_names = len(meta["names"])
    coeffs = meta["coefficients"]
    if coeffs.shape[0] in (n_names, n_active):
        ci = channel_index if coeffs.shape[0] == n_names else row
        coeff = coeffs[ci]
    elif coeffs.shape[1] in (n_names, n_active):
        ci = channel_index if coeffs.shape[1] == n_names else row
        coeff = coeffs[:, ci]
    else:
        raise ValueError("AIScalingCoefficients dimensions do not match channels")
    scales = meta["scales"]
    scale = float(scales[channel_index] if len(scales) == n_names else scales[row])
    if not np.isfinite(scale) or scale <= 0 or not np.all(np.isfinite(coeff)):
        raise ValueError(f"Channel {channel_index + 1}: invalid calibration scale/coefficients")
    return np.polynomial.polynomial.polyval(counts, coeff) / scale


def _resolve_optional_channel(meta, aliases, default_index, explicit_position=None):
    if explicit_position is not None:
        index = int(explicit_position) - 1
        if index < 0 or index >= len(meta["names"]):
            raise ValueError(f"WaveSurfer channel {explicit_position} does not exist (header has {len(meta['names'])})")
        return index, "explicit_position"
    matches = [i for i, name in enumerate(meta["names"]) if name.casefold() in aliases]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous WaveSurfer channel names for {sorted(aliases)}")
    if matches:
        return matches[0], "recorded_channel_names"
    if default_index < len(meta["names"]):
        return default_index, "configured_channel_order"
    return None, "missing"


def read_behavior_recording(
    path,
    *,
    include_vm=False,
    include_lfp=False,
    fp_params=None,
    do3_channel=None,
    do2_channel=None,
    require_do3=True,
    require_do2=True,
    cancel=None,
    log=lambda message: None,
):
    """Stream-read only selected WaveSurfer behavior channels and demodulate enabled FP signals."""
    import h5py

    fp_cfg = fp_params or FPDemodParameters()
    mode = mode_from_channels(
        vm=include_vm,
        lfp=include_lfp,
        fp_red=fp_cfg.red_enabled,
        fp_green=fp_cfg.green_enabled,
    )
    before = source_identity(path)
    with h5py.File(str(path), "r") as handle:
        meta = _read_h5_header_meta(handle)
        fs = meta["fs"]
        active_indices = np.flatnonzero(meta["active"]).tolist()
        active_units = [meta["units"][i] for i in active_indices]
        sweeps = {}
        sweep_names = sorted(k for k in handle if k.startswith("sweep_"))
        if not sweep_names:
            raise ValueError("No sweeps found in WaveSurfer file")
        for name in sweep_names:
            check_cancel(cancel)
            ds = handle[name]["analogScans"]
            n_active = len(active_indices)
            channels_first = ds.shape[0] == n_active
            sample_count = int(ds.shape[1] if channels_first else ds.shape[0])
            if sample_count <= 0:
                continue
            entry = dict(
                recording_mode=mode,
                sampling_rate_hz=fs,
                sample_count=sample_count,
                acquisition_timestamp=float(scalar(handle[name]["timestamp"])) if "timestamp" in handle[name] else float(np.nan),
            )
            channel_map = {}
            reserved = []

            def _prov(idx, src, factor):
                row = active_indices.index(idx)
                return dict(
                    channel=idx + 1,
                    channel_name=meta["names"][idx],
                    acquired_row=row,
                    terminal_id=int(meta["terminals"][idx]) if meta["terminals"] is not None else None,
                    device_name=meta["devices"][idx],
                    mapping_source=src,
                    native_unit=meta["units"][idx],
                    native_scale=float(meta["scales"][idx]),
                    conversion_factor=float(factor),
                )

            if include_vm:
                idx, src = _resolve_optional_channel(meta, {"cell", "vm"}, 0)
                if idx is None or idx not in active_indices:
                    raise ValueError("Missing required WaveSurfer Vm/Cell channel (disabled or absent)")
                unit = meta["units"][idx]
                if unit.strip().lower() not in {"v", "mv", "uv", "µv"}:
                    raise ValueError(f"Channel {idx + 1} (Vm): unsupported unit {unit!r}")
                factor = ws_channel_factors({"header": dict(AIChannelNames=["Cell"], AIChannelUnits=[unit], AIChannelScales=[meta["scales"][idx]])})["vm_to_mV"]
                log(f"Reading Vm channel {idx + 1} ({meta['names'][idx]})...")
                entry["vm_mV"] = _read_scaled_h5_channel(handle, meta, name, idx) * factor
                channel_map["vm_mV"] = _prov(idx, src, factor)
                reserved.append(idx + 1)

            if include_lfp:
                idx, src = _resolve_optional_channel(meta, {"lfp"}, 1)
                if idx is None or idx not in active_indices:
                    raise ValueError("Missing required WaveSurfer LFP channel (disabled or absent)")
                unit = meta["units"][idx]
                if unit.strip().lower() not in {"v", "mv", "uv", "µv"}:
                    raise ValueError(f"Channel {idx + 1} (LFP): unsupported unit {unit!r}")
                factor = ws_channel_factors({"header": dict(AIChannelNames=["LFP"], AIChannelUnits=[unit], AIChannelScales=[meta["scales"][idx]])})["lfp_to_uV"]
                log(f"Reading LFP channel {idx + 1} ({meta['names'][idx]})...")
                entry["lfp_uV"] = _read_scaled_h5_channel(handle, meta, name, idx) * factor
                channel_map["lfp_uV"] = _prov(idx, src, factor)
                reserved.append(idx + 1)

            for field, aliases, default_idx, explicit, required, label in (
                ("do3_sync_V", {"harp", "do3"}, 2, do3_channel, require_do3, "DO3/Harp"),
                ("do2_syringe_V", {"syringe", "do2"}, 3, do2_channel, require_do2, "DO2/Syringe"),
            ):
                idx, src = _resolve_optional_channel(meta, aliases, default_idx, explicit)
                if idx is None or idx not in active_indices:
                    if required:
                        raise ValueError(f"Missing required WaveSurfer {label} channel (disabled or absent)")
                    continue
                if meta["units"][idx] != "V":
                    if required:
                        raise ValueError(f"Channel {idx + 1} ({label}) must have units 'V'")
                    continue
                entry[field] = _read_scaled_h5_channel(handle, meta, name, idx)
                channel_map[field] = _prov(idx, src, 1.0)
                reserved.append(idx + 1)

            fp_cfg.validate(fs, reserved_channels=tuple(reserved))
            fp_channels_data = {}
            for color in fp_cfg.enabled_colors():
                spec = fp_cfg.channel_spec(color)
                ch_idx = spec["channel"] - 1
                if ch_idx >= len(meta["names"]) or ch_idx not in active_indices:
                    raise ValueError(f"FP {color} channel {spec['channel']} is missing or disabled in WaveSurfer")
                log(f"Streaming & demodulating FP {color} (ch {spec['channel']}, {spec['carrier_hz']:g} Hz)...")
                raw_fp = _read_scaled_h5_channel(handle, meta, name, ch_idx)
                demod = demodulate_fp_channel(
                    raw_fp,
                    fs,
                    spec["carrier_hz"],
                    lowpass_hz=fp_cfg.lowpass_hz,
                    output_hz=fp_cfg.output_hz,
                    cancel=cancel,
                    progress=log,
                )
                del raw_fp
                demod["virus"] = spec["virus"]
                demod["brain_region"] = canonical_fp_region(spec["brain_region"])
                demod["channel"] = int(spec["channel"])
                demod["channel_name"] = meta["names"][ch_idx]
                demod["terminal_id"] = int(meta["terminals"][ch_idx]) if meta["terminals"] is not None else None
                demod["native_unit"] = meta["units"][ch_idx]
                fp_channels_data[color] = demod
                channel_map[f"fp_{color}"] = _prov(ch_idx, "explicit_fp_channel", 1.0)

            entry["provenance"] = dict(
                source=before,
                sweep_id=name,
                native_channel_units=active_units,
                channel_map=channel_map,
            )
            waveform_sample_count(entry, mode)
            if fp_channels_data:
                entry["fiber_photometry"] = dict(
                    channels=fp_channels_data,
                    parameters={
                        "lowpass_hz": float(fp_cfg.lowpass_hz),
                        "output_hz": float(fp_cfg.output_hz),
                        "red_carrier_hz": float(fp_cfg.red_carrier_hz),
                        "green_carrier_hz": float(fp_cfg.green_carrier_hz),
                    },
                )
            sweeps[name] = entry
    if not sweeps or source_identity(path) != before:
        raise ValueError("No sweeps, or source changed while reading")
    return dict(source=before, kind="behavior", sweeps=sweeps, clock_at_run_start=meta["clock"])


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
    custom_selection = any(isinstance(d, dict) and d.get("user_selected") for d in decisions.values())
    if custom_selection:
        chosen_levels = []
        for key, sweep in sweeps.items():
            if not decisions.get(key, {}).get("accepted", False):
                continue
            try:
                lvl, _ = step_level(sweep)
                if lvl < 0 and lvl not in chosen_levels:
                    chosen_levels.append(lvl)
            except ValueError:
                continue
        levels = np.asarray(sorted(chosen_levels), dtype=float) if chosen_levels else (
            MSN_LEVELS_PA if msn else np.asarray([legacy_selected_level(sweeps, selected_current_pA)]))
    else:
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
            if level >= 0 or level not in levels:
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
            if not msn and not custom_selection:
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
                method="equal_level_mean_full_500ms" if (msn or custom_selection) else "legacy_selected_step",
                requested_selected_current_pA=selected_current_pA,
                current_levels_pA=levels.copy(), resistance_by_level_MOhm=by_level,
                valid_level_count=int(valid.sum()), expected_level_count=len(levels),
                accepted_sweep_count=sum(r["accepted"] for r in results.values()),
                rejected_sweep_count=sum(not r["accepted"] and r["exclusion_reason"] != "Outside selected resistance levels" for r in results.values()),
                outside_range_sweep_count=sum(r["exclusion_reason"] == "Outside selected resistance levels" for r in results.values()),
                missing_levels_pA=levels[~valid], per_sweep_results=results, QC_decisions=decisions)


def first_ap(sweep, dvdt_threshold=20., peak_height_mV=-15., trough_window_ms=15.):
    """First AP in the injection window, threshold on smoothed dV/dt (mV/ms).

    Peak search identifies an AP neighborhood; the saved current/voltage are at
    its threshold sample in the ORIGINAL traces, not at the peak or an average.
    """
    if not np.isfinite(trough_window_ms) or trough_window_ms <= 0:
        raise ValueError("AP post-peak trough search window must be positive (ms)")
    _, start, stop = injection_samples(sweep)
    fs = sweep["sampling_rate_hz"]
    vm = np.asarray(sweep["vm_mV"])
    if not np.isfinite(vm[start:stop]).all():
        raise ValueError("Nonfinite Vm in ramp window")
    radius = max(3, round(.005 * fs))
    trough_radius = max(1, round((float(trough_window_ms) / 1000.) * fs))
    smoothing = max(5, round(.00055 * fs))
    smoothing += smoothing % 2 == 0
    if peak_height_mV is None:
        candidate_peaks, _ = detect_step_aps(sweep, dvdt_threshold=dvdt_threshold,
                                             peak_height_mV=None, trough_window_ms=trough_window_ms)
    else:
        peaks, _ = find_peaks(vm, height=peak_height_mV, distance=max(1, round(.002 * fs)), prominence=10)
        candidate_peaks = peaks[(peaks >= start) & (peaks < stop)]
    for peak in candidate_peaks:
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
        trough_end = min(stop, int(peak) + trough_radius + 1)
        post_seg = vm[int(peak):trough_end]
        bad_post = np.flatnonzero(~np.isfinite(post_seg))
        if len(bad_post):
            post_seg = post_seg[:bad_post[0]]
        trough_rel = int(np.argmin(post_seg)) if len(post_seg) > 1 else 0
        trough_sample = int(peak) + trough_rel if trough_rel > 0 else -1
        trough_vm = float(vm[trough_sample]) if trough_sample >= 0 else np.nan
        return dict(threshold_sample=threshold, threshold_time_s=threshold / fs,
                    threshold_vm_mV=float(vm[threshold]), rheobase_pA=current,
                    peak_sample=int(peak), peak_vm_mV=float(vm[peak]),
                    trough_sample=trough_sample,
                    trough_time_s=trough_sample / fs if trough_sample >= 0 else np.nan,
                    trough_vm_mV=trough_vm,
                    trough_window_ms=float(trough_window_ms),
                    ahp_mV=float(vm[threshold] - trough_vm) if np.isfinite(trough_vm) else np.nan,
                    amplitude_mV=float(vm[peak] - vm[threshold]),
                    peak_upstroke_mV_ms=float(derivative[upstroke]),
                    peak_downstroke_mV_ms=float(np.min(derivative)), smoothing_samples=int(smoothing))
    raise ValueError("No AP meeting peak/prominence and dV/dt criteria in injection window")


def ramp_rheobase(sweeps, decisions=None, dvdt_threshold=20., trough_window_ms=15.):
    decisions = decisions or {}
    results = {}
    for key, sweep in sweeps.items():
        decision = decisions.get(key, {})
        threshold = float(decision.get("dvdt_threshold_mV_ms", dvdt_threshold))
        trough_win = float(decision.get("ap_trough_window_ms",
                           decision.get("trough_window_ms",
                           sweep.get("ap_trough_window_ms", trough_window_ms))))
        entry = dict(sweep, accepted=False, exclusion_reason="", rheobase_pA=np.nan,
                     threshold_sample=-1, threshold_vm_mV=np.nan,
                     trough_sample=-1, trough_time_s=np.nan, trough_vm_mV=np.nan,
                     trough_window_ms=trough_win, dvdt_threshold_mV_ms=threshold,
                     QC_decision=decision)
        try:
            if not np.isfinite(threshold) or threshold <= 0:
                raise ValueError("dV/dt threshold must be positive")
            if not np.isfinite(trough_win) or trough_win <= 0:
                raise ValueError("AP post-peak trough search window must be positive (ms)")
            entry.update(first_ap(sweep, threshold, trough_window_ms=trough_win))
            entry["accepted"] = bool(decision.get("accepted", True))
            if not entry["accepted"]:
                entry["exclusion_reason"] = decision.get("reason") or "Rejected in QC"
        except ValueError as error:
            entry["exclusion_reason"] = str(error)
        results[key] = entry
    valid = [r["rheobase_pA"] for r in results.values() if r["accepted"]]
    valid_troughs = [r["trough_vm_mV"] for r in results.values()
                     if r["accepted"] and np.isfinite(r.get("trough_vm_mV", np.nan))]
    return dict(mean_pA=float(np.mean(valid)) if valid else np.nan, valid_count=len(valid),
                expected_count=len(results),
                trough_vm_mV_mean=float(np.mean(valid_troughs)) if valid_troughs else np.nan,
                ap_trough_window_ms=float(trough_window_ms),
                sweeps=results,
                method="first_AP_dVdt_threshold_measured_current_no_holding_subtraction")


def step_ap_properties(sweep, peaks, dvdt_threshold=20., trough_window_ms=15.):
    """Measure every detected step AP without crossing gaps or neighboring peaks."""
    if not np.isfinite(trough_window_ms) or trough_window_ms <= 0:
        raise ValueError("AP post-peak trough search window must be positive (ms)")
    _, start, stop = injection_samples(sweep)
    fs, vm = float(sweep["sampling_rate_hz"]), np.asarray(sweep["vm_mV"], float)
    radius = max(3, round(.005 * fs))
    trough_radius = max(1, round((float(trough_window_ms) / 1000.) * fs))
    smoothing = max(5, round(.00055 * fs))
    smoothing += smoothing % 2 == 0
    results = {}
    for index, peak in enumerate(peaks):
        peak = int(peak)
        left = max(start, int(peaks[index-1])+1 if index else start)
        right = min(stop, int(peaks[index+1]) if index+1 < len(peaks) else stop)
        lo, hi = max(left, peak-radius), min(right, peak+radius+1)
        entry = dict(peak_sample=peak, peak_time_s=peak/fs, peak_vm_mV=float(vm[peak]),
                     threshold_sample=-1, threshold_vm_mV=np.nan,
                     trough_sample=-1, trough_time_s=np.nan, trough_vm_mV=np.nan, ahp_mV=np.nan,
                     trough_window_ms=float(trough_window_ms),
                     amplitude_mV=np.nan, halfwidth_ms=np.nan,
                     half_rise_time_s=np.nan, half_fall_time_s=np.nan,
                     amplitude_reason="", halfwidth_reason="", trough_reason="",
                     dvdt_threshold_mV_ms=dvdt_threshold, smoothing_samples=int(smoothing))
        results[str(index)] = entry
        wave = vm[lo:hi]
        if len(wave) < smoothing or not np.isfinite(wave).all():
            entry["amplitude_reason"] = entry["halfwidth_reason"] = entry["trough_reason"] = "Incomplete/nonfinite AP neighborhood"
            continue
        derivative = np.gradient(savgol_filter(wave, smoothing, 3), 1000/fs)
        upstroke = int(np.argmax(derivative[:peak-lo+1]))
        candidates = np.flatnonzero(derivative[:upstroke+1] >= dvdt_threshold)
        if not len(candidates) or candidates[0] == 0:
            entry["amplitude_reason"] = entry["halfwidth_reason"] = entry["trough_reason"] = "No complete AP threshold crossing"
            continue
        threshold = lo + int(candidates[0])
        amplitude = float(vm[peak]-vm[threshold])
        if amplitude <= 0 or threshold >= peak:
            entry["amplitude_reason"] = entry["halfwidth_reason"] = entry["trough_reason"] = "No positive threshold-to-peak amplitude"
            continue
        entry.update(threshold_sample=threshold, threshold_vm_mV=float(vm[threshold]), amplitude_mV=amplitude)
        half = vm[threshold] + amplitude/2
        rise = np.flatnonzero((vm[threshold:peak] < half) & (vm[threshold+1:peak+1] >= half))
        # Stop at the first nonfinite sample; never search through a QC/data gap.
        tail = vm[peak:right]
        bad = np.flatnonzero(~np.isfinite(tail))
        if len(bad):
            tail = tail[:bad[0]]
        trough_tail = tail[:trough_radius + 1]
        if len(trough_tail) > 1:
            trough_rel = int(np.argmin(trough_tail))
            if trough_rel > 0:
                trough_sample = peak + trough_rel
                trough_vm = float(vm[trough_sample])
                entry.update(trough_sample=trough_sample, trough_time_s=trough_sample/fs,
                             trough_vm_mV=trough_vm, ahp_mV=float(vm[threshold] - trough_vm))
            else:
                entry["trough_reason"] = "No post-peak repolarization trough"
        else:
            entry["trough_reason"] = "Insufficient samples after peak"
        fall = np.flatnonzero((tail[:-1] >= half) & (tail[1:] < half))
        if not len(rise) or not len(fall):
            entry["halfwidth_reason"] = "Missing half-amplitude crossing before injection/neighbor/gap boundary"
            continue
        def crossing(i):
            return (i + (half-vm[i])/(vm[i+1]-vm[i]))/fs
        rising, falling = crossing(threshold+int(rise[-1])), crossing(peak+int(fall[0]))
        entry.update(half_rise_time_s=rising, half_fall_time_s=falling, halfwidth_ms=1000*(falling-rising))
    return results


def detect_step_aps(sweep, dvdt_threshold=20., peak_height_mV=None, trough_window_ms=15.):
    """Detect step APs during the current injection period [start, stop) using slope threshold (dV/dt, mV/ms)."""
    if not np.isfinite(dvdt_threshold) or dvdt_threshold <= 0:
        raise ValueError("Characterization AP slope threshold (dV/dt) must be positive (mV/ms)")
    if not np.isfinite(trough_window_ms) or trough_window_ms <= 0:
        raise ValueError("AP post-peak trough search window must be positive (ms)")
    _, start, stop = injection_samples(sweep)
    fs = float(sweep["sampling_rate_hz"])
    vm = np.asarray(sweep["vm_mV"], dtype=float)
    min_dist = max(1, round(.002 * fs))
    radius = max(3, round(.005 * fs))
    smoothing = max(5, round(.00055 * fs))
    smoothing += smoothing % 2 == 0
    segment = vm[start:stop]
    if peak_height_mV is not None:
        if not np.isfinite(peak_height_mV):
            raise ValueError("Characterization AP peak height must be finite (mV)")
        peaks, _ = find_peaks(segment, height=peak_height_mV, distance=min_dist)
        candidate_peaks = np.asarray(peaks + start, dtype=int)
        ap_props = step_ap_properties(sweep, candidate_peaks, dvdt_threshold=dvdt_threshold,
                                      trough_window_ms=trough_window_ms)
        return candidate_peaks, ap_props

    if len(segment) < 3:
        return np.empty(0, dtype=int), {}
    if np.isfinite(segment).all() and len(segment) >= smoothing:
        dvdt = np.gradient(savgol_filter(segment, smoothing, 3), 1000. / fs)
    else:
        dvdt = np.gradient(segment, 1000. / fs)
    dvdt_clean = np.where(np.isfinite(dvdt), dvdt, -np.inf)
    upstrokes, _ = find_peaks(dvdt_clean, height=dvdt_threshold, distance=min_dist)
    candidate_peaks = []
    for up in upstrokes:
        up_idx = start + int(up)
        win_stop = min(stop, up_idx + radius + 1)
        win = vm[up_idx:win_stop]
        if not len(win) or not np.isfinite(win).any():
            continue
        local_peaks, _ = find_peaks(win)
        peak = up_idx + (int(local_peaks[0]) if len(local_peaks) else int(np.nanargmax(win)))
        if candidate_peaks and peak - candidate_peaks[-1] < min_dist:
            if vm[peak] > vm[candidate_peaks[-1]]:
                candidate_peaks[-1] = peak
        else:
            candidate_peaks.append(peak)
    candidate_peaks = np.asarray(candidate_peaks, dtype=int)
    raw_props = step_ap_properties(sweep, candidate_peaks, dvdt_threshold=dvdt_threshold,
                                   trough_window_ms=trough_window_ms)
    confirmed_peaks = np.asarray([entry["peak_sample"] for entry in raw_props.values()
                                  if entry["threshold_sample"] >= start], dtype=int)
    ap_props = step_ap_properties(sweep, confirmed_peaks, dvdt_threshold=dvdt_threshold,
                                  trough_window_ms=trough_window_ms)
    return confirmed_peaks, ap_props


def calculate_sag_and_resting(sweep, level, cell_type, sag_peak_window_s=(0., .1), sag_steady_window_s=(.4, .5)):
    """Compute resting Vm and voltage sag using configurable early-trough and steady-state windows."""
    first, start, stop = injection_samples(sweep, baseline=True)
    vm = np.asarray(sweep["vm_mV"], dtype=float)
    fs = float(sweep["sampling_rate_hz"])
    if cell_type == "CIN":
        cleaned = remove_aps_and_interpolate_legacy(vm.copy(), sampling_rate=fs, peak_height=0, dvdt_threshold=20)
        vm = np.asarray(cleaned[0] if isinstance(cleaned, tuple) else cleaned, dtype=float)
    duration_s = (stop - start) / fs
    p_start, p_end = float(sag_peak_window_s[0]), float(sag_peak_window_s[1])
    s_start, s_end = float(sag_steady_window_s[0]), float(sag_steady_window_s[1])
    if not (np.isfinite([p_start, p_end, s_start, s_end]).all()
            and 0. <= p_start < p_end <= duration_s + 1e-9
            and 0. <= s_start < s_end <= duration_s + 1e-9):
        raise ValueError("Sag peak and steady-state windows must be within the injection duration (0 <= start < end <= duration)")
    p0 = max(start, min(stop - 1, start + int(round(p_start * fs))))
    p1 = max(p0 + 1, min(stop, start + int(round(p_end * fs)) + 1))
    s0 = max(start, min(stop - 1, start + int(round(s_start * fs))))
    s1 = max(s0 + 1, min(stop, start + int(round(s_end * fs))))
    resting_vm = float(np.nanmean(vm[first:start])) if np.isfinite(vm[first:start]).any() else np.nan
    early_seg = vm[p0:p1]
    steady_seg = vm[s0:s1]
    if not len(early_seg) or not np.isfinite(early_seg).any() or not len(steady_seg) or not np.isfinite(steady_seg).any():
        return dict(resting_vm_mV=resting_vm, value_mV=np.nan, sag_amplitude_mV=np.nan,
                    trough_vm_mV=np.nan, trough_sample=-1, trough_time_s=np.nan, steady_vm_mV=np.nan,
                    peak_window_s=np.asarray([p_start, p_end], float),
                    steady_window_s=np.asarray([s_start, s_end], float),
                    peak_samples=np.asarray([p0, p1], int), steady_samples=np.asarray([s0, s1], int))
    min_rel = int(np.nanargmin(early_seg))
    trough_sample = p0 + min_rel
    trough_vm = float(vm[trough_sample])
    steady_vm = float(np.nanmean(steady_seg))
    sag_val = float(trough_vm - steady_vm)
    return dict(resting_vm_mV=resting_vm, value_mV=sag_val, sag_amplitude_mV=float(abs(sag_val)),
                trough_vm_mV=trough_vm, trough_sample=trough_sample, trough_time_s=trough_sample / fs,
                steady_vm_mV=steady_vm,
                peak_window_s=np.asarray([p_start, p_end], float),
                steady_window_s=np.asarray([s_start, s_end], float),
                peak_samples=np.asarray([p0, p1], int), steady_samples=np.asarray([s0, s1], int))


def _summarize_characterization_subset(rows, detected_props, selected_current_pA, resting, sag_info):
    firing = sorted({r["current_pA"] for r in rows.values() if r["spike_count"] and r["current_pA"] > 0})
    rheobase = next((i for i in firing if i + 25 in firing), np.nan)
    reason = "" if np.isfinite(rheobase) else "No firing level confirmed by APs at the next 25 pA level"
    per_sweep = {key: detected_props[key] for key, row in rows.items() if row["current_pA"] == rheobase}
    aps = [ap for sweep in per_sweep.values() for ap in sweep.values()]
    summary = dict(current_pA=rheobase, confirmation_current_pA=rheobase+25,
                   detected_ap_count=len(aps), sweep_count=len(per_sweep), per_sweep=per_sweep,
                   reason=reason, method="equal_AP_mean_at_confirmed_step_rheobase")
    for field in ("threshold_vm_mV", "trough_vm_mV", "ahp_mV", "amplitude_mV", "halfwidth_ms", "peak_vm_mV"):
        valid = [ap[field] for ap in aps if np.isfinite(ap.get(field, np.nan))]
        summary[field+"_mean"] = float(np.mean(valid)) if valid else np.nan
        summary[field+"_valid_count"] = len(valid)
    return dict(
        step_rheobase=dict(Rheobase_pA=rheobase, confirmation_current_pA=rheobase+25,
                           reason=reason, method="consecutive_25pA_required"),
        resting_Vm=dict(value_mV=resting, selected_current_pA=selected_current_pA),
        sag=dict(sag_info, selected_current_pA=selected_current_pA),
        rheobase_AP_properties=summary,
        F_I_curve=rows,
    )


def characterization(sweeps, cell_type, selected_current_pA=-200, peak_height_mV=None,
                     dvdt_threshold_mV_ms=20., decisions=None,
                     sag_peak_window_s=(0., .1), sag_steady_window_s=(.4, .5),
                     ap_trough_window_ms=15.):
    """Per-sweep step F-I, resting/sag and AP properties, separate from ramps.

    Rest/sag use configurable early-trough and steady-state windows on the
    selected hyperpolarizing step. Step rheobase requires confirmation at the
    next 25 pA level; unavailable stays NaN. Each AP trough is the minimum Vm
    within ``ap_trough_window_ms`` after its peak (bounded by the next AP,
    injection end, or a data gap).
    """
    if peak_height_mV is not None and not np.isfinite(peak_height_mV):
        raise ValueError("Characterization AP peak height must be finite (mV)")
    if not np.isfinite(dvdt_threshold_mV_ms) or dvdt_threshold_mV_ms <= 0:
        raise ValueError("Characterization AP slope threshold (dV/dt) must be positive (mV/ms)")
    ap_trough_window_ms = float(ap_trough_window_ms)
    if not np.isfinite(ap_trough_window_ms) or ap_trough_window_ms <= 0:
        raise ValueError("AP post-peak trough search window must be positive (ms)")
    decisions = decisions or {}
    rec_sweeps = {}
    for key, sweep in sweeps.items():
        rec_id = key.split("__", 1)[0] if "__" in key else "recording"
        rec_sweeps.setdefault(rec_id, {})[key] = sweep
    rec_selected_levels = {rec_id: legacy_selected_level(sub, selected_current_pA)
                           for rec_id, sub in rec_sweeps.items()}
    default_selected = legacy_selected_level(sweeps, selected_current_pA)
    rows, first_aps, detected, detected_props = {}, {}, {}, {}
    empty_sag = lambda: dict(
        value_mV=np.nan, sag_amplitude_mV=np.nan, trough_vm_mV=np.nan,
        trough_sample=-1, trough_time_s=np.nan, steady_vm_mV=np.nan,
        peak_window_s=np.asarray(sag_peak_window_s, float),
        steady_window_s=np.asarray(sag_steady_window_s, float),
        peak_samples=np.asarray([0, 0], int), steady_samples=np.asarray([0, 0], int),
        sweep_key="")
    rec_rest_sag = {}
    for key, sweep in sweeps.items():
        try:
            first, start, stop = injection_samples(sweep, baseline=True)
            level, measured = step_level(sweep)
        except ValueError:
            continue
        fs, vm = float(sweep["sampling_rate_hz"]), np.asarray(sweep["vm_mV"], dtype=float)
        decision = decisions.get(key, sweep.get("QC_decision", {}))
        sweep_dvdt = float(decision.get("dvdt_threshold_mV_ms", sweep.get("dvdt_threshold_mV_ms", dvdt_threshold_mV_ms)))
        if not np.isfinite(sweep_dvdt) or sweep_dvdt <= 0:
            raise ValueError(f"Sweep {key}: dV/dt slope threshold must be positive (mV/ms)")
        peaks, ap_props = detect_step_aps(sweep, dvdt_threshold=sweep_dvdt, peak_height_mV=peak_height_mV,
                                          trough_window_ms=ap_trough_window_ms)
        detected[key] = peaks
        detected_props[key] = ap_props
        peak_samples = np.asarray(peaks, dtype=int)
        peak_times_s = peak_samples / fs
        peak_vm_mV = np.asarray(vm[peak_samples], dtype=float) if len(peak_samples) else np.empty(0, dtype=float)
        threshold_samples = np.asarray([ap["threshold_sample"] for ap in ap_props.values()
                                        if ap.get("threshold_sample", -1) >= 0], dtype=int)
        threshold_times_s = threshold_samples / fs
        threshold_vm_mV = (np.asarray(vm[threshold_samples], dtype=float)
                           if len(threshold_samples) else np.empty(0, dtype=float))
        trough_samples = np.asarray([ap["trough_sample"] for ap in ap_props.values()
                                     if ap.get("trough_sample", -1) >= 0], dtype=int)
        trough_times_s = trough_samples / fs
        trough_vm_mV = (np.asarray(vm[trough_samples], dtype=float)
                        if len(trough_samples) else np.empty(0, dtype=float))
        sweep_ap_means = {}
        for field in ("threshold_vm_mV", "trough_vm_mV", "ahp_mV", "amplitude_mV", "halfwidth_ms"):
            vals = [ap[field] for ap in ap_props.values() if np.isfinite(ap.get(field, np.nan))]
            sweep_ap_means[field+"_mean"] = float(np.mean(vals)) if vals else np.nan
            sweep_ap_means[field+"_valid_count"] = len(vals)
        rows[key] = dict(current_pA=level, measured_step_pA=measured,
                         spike_count=len(peak_samples), rate_Hz=len(peak_samples) / ((stop - start) / fs),
                         dvdt_threshold_mV_ms=sweep_dvdt, ap_trough_window_ms=ap_trough_window_ms,
                         peak_samples=peak_samples, peak_times_s=peak_times_s, peak_vm_mV=peak_vm_mV,
                         threshold_samples=threshold_samples, threshold_times_s=threshold_times_s,
                         threshold_vm_mV=threshold_vm_mV,
                         trough_samples=trough_samples, trough_times_s=trough_times_s,
                         trough_vm_mV=trough_vm_mV, **sweep_ap_means)
        rec_id = key.split("__", 1)[0] if "__" in key else "recording"
        rec_sel = rec_selected_levels.get(rec_id, default_selected)
        if level == rec_sel and stop <= len(vm) and rec_id not in rec_rest_sag:
            rs = calculate_sag_and_resting(sweep, level, cell_type,
                                           sag_peak_window_s=sag_peak_window_s,
                                           sag_steady_window_s=sag_steady_window_s)
            rs_copy = dict(rs, sweep_key=key)
            rs_copy.pop("resting_vm_mV", None)
            rec_rest_sag[rec_id] = (rs["resting_vm_mV"], rs_copy)
        try:
            first_aps[key] = dict(first_ap(sweep, dvdt_threshold=sweep_dvdt, peak_height_mV=peak_height_mV,
                                           trough_window_ms=ap_trough_window_ms),
                                  step_current_pA=level)
        except ValueError:
            pass
    rec_ids = list(dict.fromkeys(k.split("__", 1)[0] if "__" in k else "recording" for k in rows))
    per_recording = {}
    for rec_id in rec_ids:
        sub_rows = {k: v for k, v in rows.items() if (k.split("__", 1)[0] if "__" in k else "recording") == rec_id}
        sub_props = {k: detected_props[k] for k in sub_rows}
        rec_sel = rec_selected_levels.get(rec_id, default_selected)
        r_rest, r_sag = rec_rest_sag.get(rec_id, (np.nan, empty_sag()))
        per_recording[rec_id] = _summarize_characterization_subset(
            sub_rows, sub_props, rec_sel, r_rest, r_sag)
    if rec_ids:
        primary_id = rec_ids[0]
        primary = per_recording[primary_id]
        overall = dict(
            step_rheobase=dict(primary["step_rheobase"], recording_id=primary_id),
            resting_Vm=dict(primary["resting_Vm"], recording_id=primary_id),
            sag=dict(primary["sag"], recording_id=primary_id),
            rheobase_AP_properties=dict(primary["rheobase_AP_properties"], recording_id=primary_id),
            F_I_curve=rows,
        )
    else:
        overall = _summarize_characterization_subset({}, {}, default_selected, np.nan, empty_sag())
    parameters = dict(dvdt_threshold_mV_ms=float(dvdt_threshold_mV_ms),
                      ap_trough_window_ms=ap_trough_window_ms,
                      sag_peak_window_s=np.asarray(sag_peak_window_s, float),
                      sag_steady_window_s=np.asarray(sag_steady_window_s, float),
                      fi_current_range_pA=np.asarray([-200., 200.], float))
    if peak_height_mV is not None:
        parameters["peak_height_mV"] = float(peak_height_mV)
    return dict(overall, AP_properties=first_aps, per_recording=per_recording, parameters=parameters)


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

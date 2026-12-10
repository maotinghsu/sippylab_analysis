"""Versioned, self-contained numerical datasets for the new infusion workflow.

No pickles and no AVI embedding. Arrays stay native-rate, numeric HDF5 datasets;
DataFrames are column groups with explicit column/index metadata (including DLC
MultiIndex columns). The old intermediate structure is neither read nor written.
"""
from datetime import datetime, timezone
from copy import deepcopy
from pathlib import Path
import csv
import json
import os

import h5py
import numpy as np
import pandas as pd

from .video_storage import atomic_json, reserve_run, safe_component, check_cancel
from .infusion_intrinsic import (read_recording, recording_ids, membrane_resistance,
                                 characterization, ramp_rheobase)
from .infusion_trimming import validate_exclusions
from .infusion_signals import (has_video, mode_has_fp, mode_has_lfp, mode_has_vm,
                               recording_mode, session_channels, waveform_sample_count)
from .infusion_resistance import analyze_resistance, ensure_resistance, METRICS
from .infusion_membrane import (analyze_membrane, ensure_membrane,
                               METRICS as MEMBRANE_METRICS, MembraneParameters)

SCHEMA_VERSION = "infusion_intermediate_v5"
SUPPORTED_SCHEMAS = {
    "infusion_intermediate_v1",
    "infusion_intermediate_v2",
    "infusion_intermediate_v3",
    "infusion_intermediate_v4",
    SCHEMA_VERSION,
}
LFP_ONLY_SCHEMAS = {"infusion_intermediate_v3", "infusion_intermediate_v4", SCHEMA_VERSION}
FP_SCHEMAS = {SCHEMA_VERSION}
INTRINSIC_COLUMNS = ["mouse_id", "raw_cell_id", "cell_type", "session_id", "treatment", "dose_mg_kg",
    "membrane_resistance_MOhm", "resistance_valid_levels", "resistance_expected_levels", "step_Rheobase_pA",
    "resting_Vm_mV", "sag_mV", "sag_amplitude_mV",
    "ramp_pre_rheobase_pA", "ramp_pre_valid_count", "ramp_pre_expected_count",
    "ramp_post_rheobase_pA", "ramp_post_valid_count", "ramp_post_expected_count",
    "ramp_pre_status", "ramp_post_status", "step_confirmation_current_pA",
    "rheobase_AP_threshold_vm_mV_mean", "rheobase_AP_trough_vm_mV_mean",
    "rheobase_AP_amplitude_mV_mean", "rheobase_AP_halfwidth_ms_mean",
    "rheobase_AP_threshold_vm_mV_valid_count", "rheobase_AP_trough_vm_mV_valid_count",
    "rheobase_AP_amplitude_mV_valid_count", "rheobase_AP_halfwidth_ms_valid_count",
    "rheobase_AP_detected_ap_count", "rheobase_AP_sweep_count", "rheobase_AP_reason",
    "resistance_series_MOhm", "resistance_total_MOhm", "resistance_membrane_MOhm",
    "resistance_method_version", "legacy_full_step_resistance_MOhm",
    "membrane_tau_ms", "membrane_capacitance_pF", "membrane_valid_levels",
    "membrane_method_version"]


def new_dataset(mouse_id, mouse_information=None):
    mouse_id = safe_component(mouse_id, "Mouse ID")
    return dict(metadata=dict(schema_version=SCHEMA_VERSION,
                              mouse_information=dict(mouse_information or {}, mouse_id=mouse_id),
                              parameters=dict(baseline="pre_first_measured_WS_DO2", baseline_ddof=0),
                              source_files={}, created_utc=datetime.now(timezone.utc).isoformat()),
                cells={}, lfp_sessions={}, fp_sessions={})


def iter_sessions(dataset):
    """Yield (raw_cell_id or None, session_id, session) without inventing cells."""
    for cell_id, cell in dataset["cells"].items():
        for session_id, session in cell["sessions"].items():
            yield cell_id, session_id, session
    for session_id, session in dataset.get("lfp_sessions", {}).items():
        yield None, session_id, session
    for session_id, session in dataset.get("fp_sessions", {}).items():
        yield None, session_id, session


def get_session(dataset, cell_id, session_id):
    if cell_id is None:
        if session_id in dataset.get("lfp_sessions", {}):
            return dataset["lfp_sessions"][session_id]
        return dataset["fp_sessions"][session_id]
    return dataset["cells"][cell_id]["sessions"][session_id]


def add_lfp_session(dataset, session_id, session):
    session_id = safe_component(session_id, "Session ID")
    if session_id in dataset.get("lfp_sessions", {}) or session_id in dataset.get("fp_sessions", {}):
        raise ValueError(f"Unpatched session {session_id} already exists; reopen it instead")
    if recording_mode(session) != "lfp_only":
        raise ValueError("An unpatched LFP session must explicitly use recording type lfp_only")
    validate_session(session, SCHEMA_VERSION)
    dataset.setdefault("lfp_sessions", {})[session_id] = session
    dataset["metadata"]["schema_version"] = SCHEMA_VERSION


def add_fp_session(dataset, session_id, session):
    session_id = safe_component(session_id, "Session ID")
    if session_id in dataset.get("fp_sessions", {}) or session_id in dataset.get("lfp_sessions", {}):
        raise ValueError(f"Unpatched session {session_id} already exists; reopen it instead")
    if recording_mode(session) not in {"fp_only", "lfp_fp"}:
        raise ValueError("An unpatched FP session must use recording type fp_only or lfp_fp")
    if session["alignment"]["QC_status"] != "accepted":
        raise ValueError("Accept alignment/combined QC before adding the session")
    validate_session(session, SCHEMA_VERSION)
    dataset.setdefault("fp_sessions", {})[session_id] = session
    dataset["metadata"]["schema_version"] = SCHEMA_VERSION


def read_cell_recordings(paths, kind, mouse_id, raw_cell_id, window_s=None,
                         log=lambda message: None, cancel=lambda: False):
    recordings = {}
    for path in paths:
        check_cancel(cancel)
        mouse, cell, recording = recording_ids(path)
        if mouse != mouse_id or cell != str(raw_cell_id):
            raise ValueError(f"{path}: belongs to {mouse}/raw cell {cell}, not {mouse_id}/{raw_cell_id}")
        if recording in recordings:
            raise ValueError(f"Duplicate recording ID {recording}; choose each source once")
        log(f"Reading {kind}: {path}")
        recordings[recording] = read_recording(path, kind, window_s)
    return recordings


def flatten_sweeps(recordings):
    return {f"{recording}__{sweep}": data for recording, entry in recordings.items()
            for sweep, data in entry["sweeps"].items()}


def prepare_cell(mouse_id, raw_cell_id, cell_type, brain_regions, characterization_paths,
                 optopatch_paths, window_s=None, selected_current_pA=-200,
                 log=lambda message: None, cancel=lambda: False):
    if not characterization_paths:
        raise ValueError("Select characterization files before accepting a cell")
    character = read_cell_recordings(characterization_paths, "characterization", mouse_id,
                                    raw_cell_id, window_s, log, cancel)
    opto = read_cell_recordings(optopatch_paths, "optopatch", mouse_id, raw_cell_id, log=log, cancel=cancel)
    cell = cell_from_characterization(raw_cell_id, character, cell_type, brain_regions, selected_current_pA)
    cell["optopatch"]["recordings"] = opto
    return cell


def prepare_characterization(paths, mouse_id, raw_cell_id, window_s=None,
                              log=lambda message: None, cancel=lambda: False):
    """Read this cell only. Optopatch belongs to its own later review stage."""
    if not paths:
        raise ValueError("Select characterization files")
    return read_cell_recordings(paths, "characterization", mouse_id, raw_cell_id, window_s, log, cancel)


def cell_from_characterization(raw_cell_id, character, cell_type, brain_regions,
                               selected_current_pA=-200, peak_height_mV=None,
                               dvdt_threshold_mV_ms=20., decisions=None,
                               sag_peak_window_s=(0., .1), sag_steady_window_s=(.4, .5),
                               resistance_parameters=None, ap_trough_window_ms=15.,
                               membrane_parameters=None):
    """Calculate only after the continuous overview supplies per-cell settings."""
    sweeps = flatten_sweeps(character)
    meta = dict(raw_cell_id=str(raw_cell_id), cell_type=cell_type,
                brain_regions=brain_regions, QC_decisions=dict(accepted=False),
                initial_cell_type=cell_type, dvdt_threshold_mV_ms=float(dvdt_threshold_mV_ms),
                ap_trough_window_ms=float(ap_trough_window_ms),
                selected_current_pA=selected_current_pA,
                sag_peak_window_s=np.asarray(sag_peak_window_s, float),
                sag_steady_window_s=np.asarray(sag_steady_window_s, float))
    if peak_height_mV is not None:
        meta["peak_height_mV"] = float(peak_height_mV)
    res_analysis = analyze_resistance(character, cell_type, decisions=decisions,
        selected_current_pA=selected_current_pA, parameters=resistance_parameters)
    mem_analysis = analyze_membrane(character, cell_type, res_analysis, parameters=membrane_parameters)
    return dict(metadata=meta,
                characterization=dict(recordings=character), optopatch=dict(recordings={}),
                intrinsic_properties=dict(
                    characterization=characterization(sweeps, cell_type, selected_current_pA,
                        peak_height_mV=peak_height_mV, dvdt_threshold_mV_ms=dvdt_threshold_mV_ms,
                        decisions=decisions, sag_peak_window_s=sag_peak_window_s,
                        sag_steady_window_s=sag_steady_window_s,
                        ap_trough_window_ms=ap_trough_window_ms),
                    membrane_resistance=membrane_resistance(sweeps, cell_type, decisions=decisions,
                        selected_current_pA=selected_current_pA),
                    resistance_analysis=res_analysis,
                    membrane_analysis=mem_analysis,
                    ramp_by_session={}), sessions={})


def prepare_ramps(paths, mouse_id, raw_cell_id, window_s=None, log=lambda message: None,
                  cancel=lambda: False):
    if not paths:
        raise ValueError("Select the pre/post ramp file explicitly")
    recordings = read_cell_recordings(paths, "ramp", mouse_id, raw_cell_id, window_s, log, cancel)
    return ramp_rheobase(flatten_sweeps(recordings))


def missing_ramp():
    """An explicitly unrecorded test, distinct from a recorded but invalid ramp."""
    return dict(status="not_recorded", mean_pA=np.nan, valid_count=0,
                expected_count=0, method="not_recorded", sweeps={})


def session_ramp(session, period):
    """Read old results as recorded; tolerate absent optional ramps on reopening."""
    result = session.get("ramps", {}).get(period)
    return missing_ramp() if result is None else dict(result, status=result.get("status", "recorded"))


def add_session(dataset, raw_cell_id, session_id, session, pre=None, post=None):
    if not mode_has_vm(recording_mode(session)):
        raise ValueError("Store unpatched recordings under LFP/FP sessions, not numerical cells")
    cell = dataset["cells"][str(raw_cell_id)]
    session_id = safe_component(session_id, "Session ID")
    if session_id in cell["sessions"]:
        raise ValueError(f"Session {session_id} already exists in this cell; reopen it or use a distinct acquisition ID")
    if session["alignment"]["QC_status"] != "accepted":
        raise ValueError("Accept alignment/combined QC before adding the session")
    validate_exclusions(session)
    if "qc_exclusions" in session:
        dataset["metadata"]["schema_version"] = SCHEMA_VERSION
    pre = missing_ramp() if pre is None else dict(pre, status=pre.get("status", "recorded"))
    post = missing_ramp() if post is None else dict(post, status=post.get("status", "recorded"))
    session["ramps"] = dict(pre=pre, post=post)
    cell["sessions"][session_id] = session
    cell["intrinsic_properties"]["ramp_by_session"][session_id] = {
        period: {key: result[key] for key in ("mean_pA", "valid_count", "expected_count", "method", "status")}
        for period, result in (("pre", pre), ("post", post))}


def _write_node(parent, name, value):
    name = str(name)
    if not name or "/" in name:
        raise ValueError(f"Unsafe HDF5 field name: {name!r}")
    if isinstance(value, dict):
        group = parent.create_group(name)
        group.attrs["node_type"] = "dict"
        for key, item in value.items():
            _write_node(group, key, item)
    elif isinstance(value, pd.DataFrame):
        group = parent.create_group(name)
        group.attrs["node_type"] = "dataframe"
        group.attrs["columns_json"] = json.dumps(list(value.columns))
        group.attrs["column_names_json"] = json.dumps(list(value.columns.names))
        group.attrs["multiindex"] = isinstance(value.columns, pd.MultiIndex)
        storage_names = ([f"column_{i:03d}" for i in range(len(value.columns))]
                         if isinstance(value.columns, pd.MultiIndex) else [str(c) for c in value.columns])
        if len(set(storage_names)) != len(storage_names) or "index" in storage_names:
            raise ValueError("DataFrame columns must be unique and not use reserved name 'index'")
        group.attrs["storage_names_json"] = json.dumps(storage_names)
        _write_node(group, "index", value.index.to_numpy())
        for i in range(len(value.columns)):
            _write_node(group, storage_names[i], value.iloc[:, i].to_numpy())
    elif value is None:
        group = parent.create_group(name)
        group.attrs["node_type"] = "none"
    elif isinstance(value, (list, tuple)):
        group = parent.create_group(name)
        group.attrs["node_type"] = "list"
        for i, item in enumerate(value):
            _write_node(group, f"item_{i:06d}", item)
    elif isinstance(value, (str, Path)):
        node = parent.create_dataset(name, data=str(value), dtype=h5py.string_dtype("utf-8"))
        node.attrs["node_type"] = "string"
    else:
        array = np.asarray(value)
        if array.dtype.kind in "OUS":
            # Non-numeric provenance arrays only; never encode numeric traces as text.
            array = np.asarray([item.decode() if isinstance(item, bytes) else str(item)
                                for item in array.ravel()], dtype=object).reshape(array.shape)
            node = parent.create_dataset(name, data=array, dtype=h5py.string_dtype("utf-8"))
            node.attrs["node_type"] = "string_array"
        else:
            options = dict(compression="gzip", compression_opts=4, shuffle=True) if array.ndim and array.size > 100 else {}
            node = parent.create_dataset(name, data=array, **options)
            node.attrs["node_type"] = "array" if array.ndim else "scalar"


def _read_node(node):
    kind = node.attrs["node_type"]
    if kind == "dict":
        return {name: _read_node(item) for name, item in node.items()}
    if kind == "none":
        return None
    if kind == "list":
        return [_read_node(node[name]) for name in sorted(node)]
    if kind == "dataframe":
        columns = json.loads(node.attrs["columns_json"])
        names = json.loads(node.attrs["column_names_json"])
        storage_names = json.loads(node.attrs["storage_names_json"])
        data = {i: _read_node(node[storage_names[i]]) for i in range(len(columns))}
        frame = pd.DataFrame(data, index=_read_node(node["index"]))
        if node.attrs["multiindex"]:
            frame.columns = pd.MultiIndex.from_tuples([tuple(c) for c in columns], names=names)
        else:
            frame.columns = pd.Index(columns, name=names[0])
        return frame
    if kind in {"string", "string_array"}:
        return node.asstr()[()]
    return node[()]


def validate_dataset(dataset):
    version = dataset["metadata"]["schema_version"]
    if version not in SUPPORTED_SCHEMAS:
        raise ValueError("Not a supported infusion intermediate dataset; legacy files are separate")
    safe_component(dataset["metadata"]["mouse_information"]["mouse_id"], "Mouse ID")
    if dataset.get("lfp_sessions") and version not in LFP_ONLY_SCHEMAS:
        raise ValueError("LFP-only sessions require infusion_intermediate_v3 or newer")
    if dataset.get("fp_sessions") and version not in FP_SCHEMAS:
        raise ValueError("Fiber photometry sessions require infusion_intermediate_v5")
    for cell_id, cell in dataset["cells"].items():
        if str(cell["metadata"]["raw_cell_id"]) != cell_id:
            raise ValueError("Stored cell key differs from raw cell ID")
        if not cell["metadata"]["QC_decisions"].get("accepted"):
            raise ValueError("Cannot publish an unaccepted cell")
        classification = cell.get("optopatch", {}).get("classification")
        if classification is not None:
            if not classification.get("human_confirmed"):
                raise ValueError("Optopatch final type needs human confirmation before publication")
            if classification["final_type"] != cell["metadata"]["cell_type"]:
                raise ValueError("Cell type differs from its confirmed Optopatch review")
    lfp_ids = set(dataset.get("lfp_sessions", {}))
    fp_ids = set(dataset.get("fp_sessions", {}))
    for cell_id, session_id, session in iter_sessions(dataset):
        safe_component(session_id, "Session ID")
        mode = recording_mode(session)
        if cell_id is None:
            if session_id in lfp_ids and mode != "lfp_only":
                raise ValueError("LFP session recording type must be lfp_only")
            if session_id in fp_ids and mode not in {"fp_only", "lfp_fp"}:
                raise ValueError("FP session recording type must be fp_only or lfp_fp")
        elif not mode_has_vm(mode):
            raise ValueError("Patched cell session must use a Vm recording mode")
        validate_session(session, version)
        link = session["metadata"].get("baseline_reference", {})
        if link.get("role") == "followup":
            if cell_id is None or link.get("session_id") not in dataset["cells"][cell_id]["sessions"]:
                raise ValueError("Linked follow-up must reference another session under the same raw cell")
            source = dataset["cells"][cell_id]["sessions"][link["session_id"]]
            if source["metadata"].get("baseline_reference", {}).get("role") != "reference":
                raise ValueError("Linked follow-up source is not a reviewed reference session")
            if len(session["infusions"]["measured_WS"]["onset_s"]):
                raise ValueError("Linked follow-up cannot contain a measured infusion")


def _validate_fiber_photometry(fp):
    if not isinstance(fp, dict) or not isinstance(fp.get("channels"), dict) or not fp["channels"]:
        raise ValueError("Fiber photometry data must include at least one demodulated channel")
    for color, ch in fp["channels"].items():
        if color not in {"red", "green"}:
            raise ValueError(f"Unknown FP color: {color!r}")
        times = np.asarray(ch["time_s"], dtype=float)
        env = np.asarray(ch["envelope"], dtype=float)
        if times.ndim != 1 or env.ndim != 1 or len(times) == 0 or len(times) != len(env):
            raise ValueError(f"FP {color}: time_s and envelope must be nonempty 1-D arrays of equal length")
        if not np.all(np.isfinite(times)) or not np.all(np.isfinite(env)):
            raise ValueError(f"FP {color}: time_s and raw envelope must be finite")
        if len(times) > 1 and np.any(np.diff(times) <= 0):
            raise ValueError(f"FP {color}: time_s must be strictly increasing")
        for key in ("output_hz", "carrier_hz", "lowpass_hz"):
            val = float(ch[key])
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"FP {color}: {key} must be positive")
        if not isinstance(ch.get("virus"), str) or not ch["virus"].strip():
            raise ValueError(f"FP {color}: virus label is required")
        if not isinstance(ch.get("brain_region"), str) or not ch["brain_region"].strip():
            raise ValueError(f"FP {color}: brain_region is required")


def validate_session(session, version):
    mode = recording_mode(session)
    waveform_sample_count(session["wavesurfer"], mode)
    if (mode_has_fp(mode) or "fiber_photometry" in session or not has_video(session)) and version not in FP_SCHEMAS:
        raise ValueError("Fiber photometry / no-video sessions require infusion_intermediate_v5")
    if mode_has_fp(mode):
        if "fiber_photometry" not in session:
            raise ValueError(f"{mode}: missing fiber_photometry data")
        _validate_fiber_photometry(session["fiber_photometry"])
    elif "fiber_photometry" in session:
        raise ValueError(f"{mode}: unexpected fiber_photometry data")
    if not mode_has_vm(mode):
        if mode == "lfp_only" and version not in LFP_ONLY_SCHEMAS:
            raise ValueError("LFP-only sessions require infusion_intermediate_v3 or newer")
        if mode_has_lfp(mode):
            region = session["metadata"].get("lfp_region")
            if not isinstance(region, str) or not region.strip():
                raise ValueError(f"{mode} session requires an LFP region")
        if any(key in session for key in ("ramps", "intrinsic_properties", "characterization", "optopatch")):
            raise ValueError("Patch measurements are not applicable to an unpatched session")
        if session["metadata"].get("raw_cell_id") is not None:
            raise ValueError("Do not assign a raw cell ID to an unpatched session")
    else:
        for period in ("pre", "post"):
            result = session_ramp(session, period)
            if result["status"] not in {"recorded", "not_recorded"}:
                raise ValueError("Unknown saved ramp status")
            if result["status"] == "not_recorded" and (
                    not np.isnan(result["mean_pA"]) or result["valid_count"] != 0
                    or result["expected_count"] != 0 or result.get("sweeps")):
                raise ValueError("Unrecorded ramps cannot contain numerical measurements or sweeps")
    if version == "infusion_intermediate_v1" and any(
            key in session for key in ("qc_exclusions", "analysis_data", "qc_exclusion_draft")):
        raise ValueError("Exclusions require infusion_intermediate_v2 or newer; v1 readers would ignore them")
    validate_exclusions(session)
    if session["alignment"]["QC_status"] != "accepted":
        raise ValueError("Cannot publish unaccepted alignment")
    validation = session["alignment"]["DO2_validation"]
    if validation["review_required"] and not (validation["review_accepted"] and validation["review_note"].strip()):
        raise ValueError("DO2 discrepancy requires an explicit acceptance note")
    if has_video(session):
        camera = session["video"]["cam0"]
        counts = [len(camera[key]) for key in ("frames", "metrics", "tracking")]
        if len(set(counts)) != 1 or not counts[0]:
            raise ValueError("Frame/timestamp/tracking count mismatch in dataset")
        paths = camera.get("source_paths", {})
        if version in {"infusion_intermediate_v4", SCHEMA_VERSION} and not (
                paths.get("source_video") or camera.get("source_identity", {}).get("path")):
            raise ValueError("Saved infusion session needs its original cam0 video path")
    link = session["metadata"].get("baseline_reference", {})
    if link and version not in {"infusion_intermediate_v4", SCHEMA_VERSION}:
        raise ValueError("Linked baseline sessions require infusion_intermediate_v4 or newer")
    if link and link.get("role") not in {"reference", "followup"}:
        raise ValueError("Unknown linked baseline role")


def summary_rows(dataset):
    rows = []
    for cell_id, cell in dataset["cells"].items():
        intrinsic = cell["intrinsic_properties"]
        resistance = intrinsic["membrane_resistance"]
        for session_id, session in cell["sessions"].items():
            row = dict(mouse_id=dataset["metadata"]["mouse_information"]["mouse_id"], raw_cell_id=cell_id,
                       cell_type=cell["metadata"]["cell_type"], session_id=session_id,
                       treatment=session["metadata"]["treatment"], dose_mg_kg=session["metadata"]["dose_mg_kg"],
                       membrane_resistance_MOhm=resistance["mean_MOhm"],
                       resistance_valid_levels=resistance["valid_level_count"],
                       resistance_expected_levels=resistance["expected_level_count"],
                       step_Rheobase_pA=intrinsic["characterization"]["step_rheobase"]["Rheobase_pA"],
                       resting_Vm_mV=intrinsic["characterization"].get("resting_Vm", {}).get("value_mV", np.nan),
                       sag_mV=intrinsic["characterization"].get("sag", {}).get("value_mV", np.nan),
                       sag_amplitude_mV=intrinsic["characterization"].get("sag", {}).get("sag_amplitude_mV", np.nan))
            ap = intrinsic["characterization"].get("rheobase_AP_properties", {})
            protocol = intrinsic.get("resistance_analysis", {})
            row.update({"resistance_"+metric: protocol.get("summary", {}).get(metric, np.nan) for metric in METRICS})
            row.update(resistance_method_version=protocol.get("method_version", "not_calculated"),
                       legacy_full_step_resistance_MOhm=resistance["mean_MOhm"])
            mem = intrinsic.get("membrane_analysis", {})
            mem_summary = mem.get("summary", {})
            row.update(membrane_tau_ms=mem_summary.get("tau_ms", np.nan),
                       membrane_capacitance_pF=mem_summary.get("capacitance_pF", np.nan),
                       membrane_valid_levels=mem_summary.get("valid_level_count", 0),
                       membrane_method_version=mem.get("method_version", "not_calculated"))
            row["step_confirmation_current_pA"] = ap.get("confirmation_current_pA", np.nan)
            for field in ("threshold_vm_mV_mean", "trough_vm_mV_mean", "amplitude_mV_mean", "halfwidth_ms_mean",
                          "threshold_vm_mV_valid_count", "trough_vm_mV_valid_count", "amplitude_mV_valid_count",
                          "halfwidth_ms_valid_count", "detected_ap_count", "sweep_count"):
                row["rheobase_AP_"+field] = ap.get(field, np.nan)
            row["rheobase_AP_reason"] = ap.get("reason", "Not calculated in saved characterization")
            for period in ("pre", "post"):
                ramp = session_ramp(session, period)
                row.update({f"ramp_{period}_rheobase_pA": ramp["mean_pA"],
                            f"ramp_{period}_valid_count": ramp["valid_count"],
                            f"ramp_{period}_expected_count": ramp["expected_count"],
                            f"ramp_{period}_status": ramp["status"]})
            rows.append(row)
    return rows


def save_dataset(dataset, output_root, cancel=lambda: False):
    validate_dataset(dataset)
    version = dataset["metadata"]["schema_version"]
    if not any(True for _ in iter_sessions(dataset)):
        raise ValueError("Add at least one accepted session before saving")
    for cell in dataset["cells"].values():
        check_cancel(cancel)
        cell["intrinsic_properties"]["resistance_analysis"], _ = ensure_resistance(cell)
        cell["intrinsic_properties"]["membrane_analysis"], _ = ensure_membrane(
            cell, resistance=cell["intrinsic_properties"]["resistance_analysis"]
        )
    mouse = dataset["metadata"]["mouse_information"]["mouse_id"]
    sources = {}
    for cell in dataset["cells"].values():
        for kind in ("characterization", "optopatch"):
            for name, recording in cell[kind]["recordings"].items():
                sources[name] = recording["source"]
    for cell_id, session_id, session in iter_sessions(dataset):
        if cell_id is not None:
            owner = f"cell_{cell_id}"
        elif session_id in dataset.get("fp_sessions", {}):
            owner = "fp"
        else:
            owner = "lfp"
        sources[f"{owner}__{session_id}"] = session["metadata"]["source_pairing"]
    dataset["metadata"]["source_files"] = sources
    folder = reserve_run(Path(output_root) / "Infusion_Intermediate" / mouse)
    destination = folder / f"{mouse}_infusion.h5"
    temporary = folder / f"{mouse}_infusion.partial.h5"
    with h5py.File(temporary, "x") as handle:
        handle.attrs["schema_version"] = version
        for name, value in dataset.items():
            check_cancel(cancel)
            _write_node(handle, name, value)
        handle.flush()
    check_cancel(cancel)
    # Read back the numerical DLC table and FP envelopes before publishing.
    with h5py.File(temporary, "r") as handle:
        for cell_id, session_id, session in iter_sessions(dataset):
            check_cancel(cancel)
            if cell_id is not None:
                owner = handle["cells"][cell_id]["sessions"]
            elif session_id in dataset.get("fp_sessions", {}):
                owner = handle["fp_sessions"]
            else:
                owner = handle["lfp_sessions"]
            if has_video(session):
                saved = owner[session_id]["video"]["cam0"]
                actual = _read_node(saved["tracking"])
                if not actual.equals(session["video"]["cam0"]["tracking"]):
                    raise ValueError(f"Tracking readback differs for {cell_id or 'unpatched'} / {session_id}")
                stored_path = _read_node(saved["source_paths"]).get("source_video")
                expected_path = session["video"]["cam0"]["source_paths"].get("source_video")
                if stored_path != expected_path:
                    raise ValueError(f"Original video path readback differs for {session_id}")
            if "fiber_photometry" in session:
                saved_fp = _read_node(owner[session_id]["fiber_photometry"])
                for color, ch in session["fiber_photometry"]["channels"].items():
                    np.testing.assert_allclose(saved_fp["channels"][color]["envelope"], ch["envelope"], equal_nan=True)
                    if saved_fp["channels"][color]["virus"] != ch["virus"]:
                        raise ValueError(f"FP {color} virus readback differs for {session_id}")
        for raw, cell in dataset["cells"].items():
            stored = _read_node(handle[f"cells/{raw}/intrinsic_properties/resistance_analysis"])
            expected = cell["intrinsic_properties"]["resistance_analysis"]
            if stored["input_signature"] != expected["input_signature"]:
                raise ValueError("Resistance provenance failed HDF5 readback")
            for metric in METRICS:
                np.testing.assert_allclose(stored["summary"][metric], expected["summary"][metric], equal_nan=True)
            stored_mem = _read_node(handle[f"cells/{raw}/intrinsic_properties/membrane_analysis"])
            expected_mem = cell["intrinsic_properties"]["membrane_analysis"]
            if stored_mem["input_signature"] != expected_mem["input_signature"]:
                raise ValueError("Membrane provenance failed HDF5 readback")
            for metric in MEMBRANE_METRICS:
                np.testing.assert_allclose(stored_mem["summary"][metric], expected_mem["summary"][metric], equal_nan=True)
    os.replace(temporary, destination)
    rows = summary_rows(dataset)
    with (folder / "intrinsic_summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=INTRINSIC_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    resistance_rows = []
    for raw, cell in dataset["cells"].items():
        analysis = cell["intrinsic_properties"]["resistance_analysis"]
        for recording, values in analysis["per_recording"].items():
            assigned = analysis.get("assignments", {}).get(recording, {})
            resistance_rows.append(dict(mouse_id=mouse, raw_cell_id=raw, recording_id=recording,
                **{key: assigned.get(key, "") for key in ("treatment", "dose_mg_kg", "period", "recording_date")},
                **{metric: values[metric] for metric in METRICS}, valid_level_count=values["valid_level_count"],
                accepted_sweep_count=values["accepted_sweep_count"], reason=values["reason"]))
    with (folder / "resistance_recordings.csv").open("x", newline="", encoding="utf-8") as handle:
        columns = ["mouse_id", "raw_cell_id", "recording_id", "treatment", "dose_mg_kg", "period", "recording_date",
                   *METRICS, "valid_level_count", "accepted_sweep_count", "reason"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(resistance_rows)
    membrane_rows = []
    for raw, cell in dataset["cells"].items():
        analysis = cell["intrinsic_properties"]["membrane_analysis"]
        for recording, values in analysis["per_recording"].items():
            assigned = analysis.get("assignments", {}).get(recording, {})
            membrane_rows.append(dict(mouse_id=mouse, raw_cell_id=raw, recording_id=recording,
                **{key: assigned.get(key, "") for key in ("treatment", "dose_mg_kg", "period", "recording_date")},
                **{metric: values[metric] for metric in MEMBRANE_METRICS}, valid_level_count=values["valid_level_count"],
                accepted_sweep_count=values["accepted_sweep_count"], reason=values["reason"]))
    with (folder / "membrane_recordings.csv").open("x", newline="", encoding="utf-8") as handle:
        columns = ["mouse_id", "raw_cell_id", "recording_id", "treatment", "dose_mg_kg", "period", "recording_date",
                   *MEMBRANE_METRICS, "valid_level_count", "accepted_sweep_count", "reason"]
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(membrane_rows)
    char_rows = []
    for raw, cell in dataset["cells"].items():
        char = cell["intrinsic_properties"].get("characterization", {})
        for recording, values in char.get("per_recording", {}).items():
            ap = values.get("rheobase_AP_properties", {})
            char_rows.append(dict(
                mouse_id=mouse,
                raw_cell_id=raw,
                recording_id=recording,
                step_Rheobase_pA=values.get("step_rheobase", {}).get("Rheobase_pA", np.nan),
                step_confirmation_current_pA=ap.get("confirmation_current_pA", np.nan),
                resting_Vm_mV=values.get("resting_Vm", {}).get("value_mV", np.nan),
                sag_mV=values.get("sag", {}).get("value_mV", np.nan),
                sag_amplitude_mV=values.get("sag", {}).get("sag_amplitude_mV", np.nan),
                rheobase_AP_threshold_vm_mV_mean=ap.get("threshold_vm_mV_mean", np.nan),
                rheobase_AP_threshold_vm_mV_valid_count=ap.get("threshold_vm_mV_valid_count", 0),
                rheobase_AP_trough_vm_mV_mean=ap.get("trough_vm_mV_mean", np.nan),
                rheobase_AP_trough_vm_mV_valid_count=ap.get("trough_vm_mV_valid_count", 0),
                rheobase_AP_amplitude_mV_mean=ap.get("amplitude_mV_mean", np.nan),
                rheobase_AP_amplitude_mV_valid_count=ap.get("amplitude_mV_valid_count", 0),
                rheobase_AP_halfwidth_ms_mean=ap.get("halfwidth_ms_mean", np.nan),
                rheobase_AP_halfwidth_ms_valid_count=ap.get("halfwidth_ms_valid_count", 0),
                rheobase_AP_detected_ap_count=ap.get("detected_ap_count", 0),
                rheobase_AP_sweep_count=ap.get("sweep_count", 0),
                rheobase_AP_reason=ap.get("reason", ""),
            ))
    with (folder / "characterization_recordings.csv").open("x", newline="", encoding="utf-8") as handle:
        char_columns = [
            "mouse_id", "raw_cell_id", "recording_id",
            "step_Rheobase_pA", "step_confirmation_current_pA",
            "resting_Vm_mV", "sag_mV", "sag_amplitude_mV",
            "rheobase_AP_threshold_vm_mV_mean", "rheobase_AP_threshold_vm_mV_valid_count",
            "rheobase_AP_trough_vm_mV_mean", "rheobase_AP_trough_vm_mV_valid_count",
            "rheobase_AP_amplitude_mV_mean", "rheobase_AP_amplitude_mV_valid_count",
            "rheobase_AP_halfwidth_ms_mean", "rheobase_AP_halfwidth_ms_valid_count",
            "rheobase_AP_detected_ap_count", "rheobase_AP_sweep_count", "rheobase_AP_reason",
        ]
        writer = csv.DictWriter(handle, fieldnames=char_columns)
        writer.writeheader()
        writer.writerows(char_rows)
    with (folder / "session_summary.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["mouse_id", "recording_mode", "raw_cell_id", "session_id",
            "treatment", "dose_mg_kg", "lfp_region", "has_video",
            "fp_red_virus", "fp_red_region", "fp_green_virus", "fp_green_region",
            "intrinsic_status", "source_recording_id"])
        writer.writeheader()
        for cell_id, session_id, session in iter_sessions(dataset):
            meta = session["metadata"]
            region = meta.get("lfp_region", "")
            if not region and cell_id is not None:
                region = dataset["cells"][cell_id]["metadata"].get("brain_regions", {}).get("lfp", "")
            fp_ch = session.get("fiber_photometry", {}).get("channels", {})
            writer.writerow(dict(mouse_id=mouse, recording_mode=recording_mode(session), raw_cell_id=cell_id,
                session_id=session_id, treatment=meta["treatment"], dose_mg_kg=meta["dose_mg_kg"], lfp_region=region,
                has_video=has_video(session),
                fp_red_virus=fp_ch.get("red", {}).get("virus", ""),
                fp_red_region=fp_ch.get("red", {}).get("brain_region", ""),
                fp_green_virus=fp_ch.get("green", {}).get("virus", ""),
                fp_green_region=fp_ch.get("green", {}).get("brain_region", ""),
                intrinsic_status="not_applicable_no_patch" if cell_id is None else "available",
                source_recording_id=meta.get("source_recording_id", Path(meta["source_pairing"].get("wavesurfer", "")).stem)))
    atomic_json(folder / "complete.json", dict(schema_version=version, dataset=destination.name))
    return destination


def load_dataset(path):
    path = Path(path)
    with h5py.File(path, "r") as handle:
        version = handle.attrs.get("schema_version")
        if version not in SUPPORTED_SCHEMAS:
            raise ValueError("Select a new infusion HDF5, not an older intermediate file")
        dataset = {name: _read_node(node) for name, node in handle.items()}
        if dataset["metadata"]["schema_version"] != version:
            raise ValueError("File schema and dataset metadata disagree")
    validate_dataset(dataset)
    return dataset


def _read_selected_wavesurfer_fields(ws_group, fields):
    out = {}
    for key in fields:
        if key in ws_group:
            out[key] = _read_node(ws_group[key])
    return out


def _read_session_slice(session_group, sections):
    if sections == "all":
        return _read_node(session_group)
    session = {}
    for key in ("metadata", "infusions", "qc_exclusions"):
        if key in session_group:
            session[key] = _read_node(session_group[key])
    if "wavesurfer" in session_group:
        ws_meta_fields = ("sampling_rate_hz", "acquisition_timestamp")
        if sections in {"infusion", "movement", "trace_preview"} and "analysis_data" not in session_group:
            ws_fields = ws_meta_fields + ("vm_mV", "lfp_uV")
        else:
            ws_fields = ws_meta_fields
        session["wavesurfer"] = _read_selected_wavesurfer_fields(session_group["wavesurfer"], ws_fields)
    if sections == "intrinsic":
        if "ramps" in session_group:
            session["ramps"] = _read_node(session_group["ramps"])
        return session
    if "analysis_data" in session_group:
        ad_group = session_group["analysis_data"]
        ad = {}
        if sections in {"infusion", "movement", "trace_preview"} and "wavesurfer" in ad_group:
            ad["wavesurfer"] = _read_selected_wavesurfer_fields(ad_group["wavesurfer"], ("vm_mV", "lfp_uV"))
        if sections in {"movement", "movement_qc", "pupil", "trace_preview", "fp"} and "video_metrics" in ad_group:
            ad["video_metrics"] = _read_node(ad_group["video_metrics"])
        if "baseline_statistics" in ad_group:
            ad["baseline_statistics"] = _read_node(ad_group["baseline_statistics"])
        if sections == "fp" and "fiber_photometry" in ad_group:
            ad["fiber_photometry"] = _read_node(ad_group["fiber_photometry"])
        session["analysis_data"] = ad
    elif sections in {"movement", "movement_qc", "pupil", "trace_preview", "fp"} and "video" in session_group:
        session["video"] = _read_node(session_group["video"])
    if sections == "fp":
        if "fiber_photometry" in session_group:
            session["fiber_photometry"] = _read_node(session_group["fiber_photometry"])
        if "video" in session_group and "video" not in session:
            vid_group = session_group["video"]
            avail = bool(_read_node(vid_group["available"])) if "available" in vid_group else True
            if avail and "cam0" in vid_group:
                session["video"] = {"available": True, "cam0": {}}
                if "analysis_data" not in session_group:
                    session["video"] = _read_node(vid_group)
    return session


def load_sessions_slice(path, session_keys, sections="infusion"):
    """Load only requested sessions and required HDF5 groups for a given analysis category."""
    valid_sections = {"infusion", "movement", "movement_qc", "pupil", "intrinsic", "fp", "trace_preview", "all"}
    if sections not in valid_sections:
        raise ValueError(f"Unknown slice section: {sections!r}")
    path = Path(path)
    with h5py.File(path, "r") as handle:
        version = handle.attrs.get("schema_version")
        if version not in SUPPORTED_SCHEMAS:
            raise ValueError("Select a new infusion HDF5, not an older intermediate file")
        metadata = _read_node(handle["metadata"])
        if metadata["schema_version"] != version:
            raise ValueError("File schema and dataset metadata disagree")
        dataset = {"metadata": metadata, "cells": {}, "lfp_sessions": {}, "fp_sessions": {}}
        pending = list(session_keys)
        loaded = set()
        while pending:
            raw_cell_id, session_id = pending.pop(0)
            key = (None if raw_cell_id is None else str(raw_cell_id), str(session_id))
            if key in loaded:
                continue
            loaded.add(key)
            cell_id, sid = key
            if cell_id is None:
                if "fp_sessions" in handle and sid in handle["fp_sessions"]:
                    sess = _read_session_slice(handle["fp_sessions"][sid], sections)
                    dataset["fp_sessions"][sid] = sess
                elif "lfp_sessions" in handle and sid in handle["lfp_sessions"]:
                    sess = _read_session_slice(handle["lfp_sessions"][sid], sections)
                    dataset["lfp_sessions"][sid] = sess
                else:
                    raise KeyError(f"Missing unpatched session {sid} in {path}")
            else:
                if "cells" not in handle or cell_id not in handle["cells"]:
                    raise KeyError(f"Missing cell {cell_id} in {path}")
                cell_group = handle["cells"][cell_id]
                if cell_id not in dataset["cells"]:
                    dataset["cells"][cell_id] = {
                        "metadata": _read_node(cell_group["metadata"]),
                        "sessions": {},
                    }
                sessions_group = cell_group["sessions"]
                if sid not in sessions_group:
                    raise KeyError(f"Missing session {sid} for cell {cell_id} in {path}")
                sess = _read_session_slice(sessions_group[sid], sections)
                dataset["cells"][cell_id]["sessions"][sid] = sess
                link = sess.get("metadata", {}).get("baseline_reference", {})
                if link.get("role") == "followup" and link.get("session_id"):
                    ref_key = (cell_id, str(link["session_id"]))
                    if ref_key not in loaded:
                        pending.append(ref_key)
    return dataset


def dataset_with_edited_session(dataset, cell_id, session_id, session, source_path):
    """Fork a whole mouse for versioned saving, without touching active work.

    Unchanged native arrays can safely be shared in memory: save_dataset reads
    them, and QC edits only a selected session's derived analysis/provenance.
    """
    validate_exclusions(session)
    edited = dict(dataset, metadata=deepcopy(dataset["metadata"]), cells=dict(dataset["cells"]))
    if cell_id is None:
        if session_id in dataset.get("fp_sessions", {}):
            edited["fp_sessions"] = dict(dataset.get("fp_sessions", {}), **{session_id: session})
        else:
            edited["lfp_sessions"] = dict(dataset.get("lfp_sessions", {}), **{session_id: session})
    else:
        cell = dict(dataset["cells"][cell_id], sessions=dict(dataset["cells"][cell_id]["sessions"]))
        cell["sessions"][session_id] = session
        edited["cells"][cell_id] = cell
    edited["metadata"].update(schema_version=SCHEMA_VERSION,
        revision_source=dict(dataset_path=str(source_path), raw_cell_id=cell_id,
                             session_id=session_id, edited_utc=datetime.now(timezone.utc).isoformat()))
    return edited

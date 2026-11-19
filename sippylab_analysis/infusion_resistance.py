"""Protocol-timed resistance, separate from the historical full-step estimate."""
from dataclasses import asdict, dataclass
from copy import deepcopy
import hashlib
import json

import numpy as np

from .infusion_intrinsic import MSN_TYPES, MSN_LEVELS_PA, step_level

METHOD_VERSION = "resistance_v1"
METRICS = ("series_MOhm", "total_MOhm", "membrane_MOhm")


@dataclass(frozen=True)
class ResistanceParameters:
    baseline_s: float = .5
    series_delay_s: float = .001
    total_start_s: float = .2
    total_end_s: float = .5

    def validate(self):
        values = np.asarray(list(asdict(self).values()), float)
        if not np.isfinite(values).all() or self.baseline_s <= 0:
            raise ValueError("Resistance timing must be finite with a positive baseline")
        if not 0 < self.series_delay_s < self.total_start_s < self.total_end_s:
            raise ValueError("Require 0 < series delay < total start < total end (from injection onset)")
        return self


def parameters_value(value=None):
    return (value if isinstance(value, ResistanceParameters) else ResistanceParameters(**(value or {}))).validate()


def _bounds(start, stop, fs, length):
    first, last = int(np.ceil(start*fs-1e-8)), int(np.ceil(stop*fs-1e-8))
    if first < 0 or last > length or last <= first:
        raise ValueError("Incomplete resistance measurement window")
    return first, last


def _sweep(sweep, decision, parameters, levels):
    result = dict(accepted=False, exclusion_reason="", QC_decision=deepcopy(decision),
                  current_level_pA=np.nan, **{metric: np.nan for metric in METRICS})
    try:
        if not decision.get("accepted", True):
            raise ValueError(decision.get("reason") or "Rejected in saved QC")
        fs = float(sweep["sampling_rate_hz"])
        vm, current = (np.asarray(sweep[k], float) for k in ("vm_mV", "current_pA"))
        if not np.isfinite(fs) or fs <= 0 or vm.ndim != 1 or current.shape != vm.shape:
            raise ValueError("Invalid sampling rate or Vm/current arrays")
        onset, offset = np.asarray(sweep["injection_window_s"], float)
        if not np.isfinite([onset, offset]).all() or offset <= onset:
            raise ValueError("Invalid injection window")
        if onset + parameters.total_end_s > offset + 1e-9:
            raise ValueError("Injection is shorter than the requested total-resistance window")
        baseline = _bounds(onset-parameters.baseline_s, onset, fs, len(vm))
        injection = _bounds(onset, offset, fs, len(vm))
        total = _bounds(onset+parameters.total_start_s, onset+parameters.total_end_s, fs, len(vm))
        if not np.isfinite(current[baseline[0]:injection[1]]).all():
            raise ValueError("Nonfinite current in baseline/injection")
        level, measured = step_level(sweep)
        result.update(current_level_pA=level, measured_step_pA=measured,
                      baseline_samples=np.array(baseline), total_samples=np.array(total),
                      injection_window_s=np.array([onset, offset]), sampling_rate_hz=fs,
                      provenance=deepcopy(sweep.get("provenance", {})))
        if level == 0 or level not in levels:
            raise ValueError("Outside selected resistance levels")
        position = (onset+parameters.series_delay_s)*fs
        if abs(position-round(position)) < 1e-8:
            position = float(round(position))
        left, right = int(np.floor(position)), int(np.ceil(position))
        if left < injection[0] or right >= injection[1]:
            raise ValueError("Series measurement is outside the injection")
        before, steady = vm[slice(*baseline)], vm[slice(*total)]
        if not all(np.isfinite(v).all() for v in (before, steady, vm[left:right+1])):
            raise ValueError("Nonfinite Vm in a resistance measurement window")
        baseline_vm = float(np.mean(before))
        series_vm = float(vm[left] if left == right else vm[left]*(right-position)+vm[right]*(position-left))
        total_vm = float(np.mean(steady))
        series_r, total_r = (1000*(v-baseline_vm)/level for v in (series_vm, total_vm))
        result.update(accepted=True, baseline_mean_mV=baseline_vm, series_voltage_mV=series_vm,
                      total_mean_mV=total_vm, series_time_s=onset+parameters.series_delay_s,
                      series_sample_position=position, series_sample_indices=np.array([left, right]),
                      series_MOhm=series_r, total_MOhm=total_r, membrane_MOhm=total_r-series_r,
                      warning="Negative resistance; inspect trace/QC" if min(series_r, total_r, total_r-series_r) < 0 else "")
    except (ValueError, KeyError, TypeError, IndexError) as error:
        result["exclusion_reason"] = str(error)
    return result


def summarize_sweeps(results, levels, msn, custom_selection=False):
    """Identical accepted sweeps for all three metrics; equal available-level weights."""
    selected = [r for r in results.values() if r["accepted"]]
    if not msn and not custom_selection:
        selected = selected[:1]
    valid_levels = [level for level in levels if any(r["current_level_pA"] == level for r in selected)]
    per_level = {str(float(level)): {metric: float(np.mean([r[metric] for r in selected
        if r["current_level_pA"] == level])) for metric in METRICS} for level in valid_levels}
    return dict({metric: float(np.mean([r[metric] for r in per_level.values()])) if per_level else np.nan
                 for metric in METRICS},
                per_level=per_level, current_levels_pA=np.asarray(levels, float),
                missing_levels_pA=np.asarray([v for v in levels if v not in valid_levels], float),
                valid_level_count=len(valid_levels), expected_level_count=len(levels),
                accepted_sweep_count=len(selected), rejected_sweep_count=sum(not r["accepted"] for r in results.values()),
                reason="" if selected else "No accepted complete resistance sweeps",
                aggregation="equal_level_means" if (msn or custom_selection) else "first_accepted_selected_step")


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def analysis_signature(recordings, cell_type, decisions, selected_current_pA, parameters):
    # Native signal digests also detect edited/replaced traces with unchanged shapes.
    sources = {name: dict(source=entry.get("source", {}), sweeps={key: dict(
        sampling_rate_hz=sweep.get("sampling_rate_hz"), injection_window_s=sweep.get("injection_window_s"),
        vm_length=len(sweep.get("vm_mV", [])), current_length=len(sweep.get("current_pA", [])),
        provenance=sweep.get("provenance", {}),
        signal_digests={field: hashlib.sha256(np.asarray(sweep.get(field, []), dtype="<f8").tobytes()).hexdigest()
                        for field in ("vm_mV", "current_pA")}) for key, sweep in entry.get("sweeps", {}).items()})
        for name, entry in recordings.items()}
    value = dict(sources=sources, cell_type="MSN" if cell_type.strip().lower() in MSN_TYPES else cell_type,
                 QC_decisions=decisions, selected_current_pA=selected_current_pA,
                 parameters=asdict(parameters), method_version=METHOD_VERSION)
    return hashlib.sha256(json.dumps(value, default=_json_value, sort_keys=True).encode()).hexdigest()


def analyze_resistance(recordings, cell_type, decisions=None, selected_current_pA=-200, parameters=None):
    parameters = parameters_value(parameters)
    decisions = decisions or {}
    msn = cell_type.strip().lower() in MSN_TYPES
    custom_selection = any(isinstance(d, dict) and d.get("user_selected") for d in decisions.values())
    sweeps = {f"{name}__{key}": sweep for name, entry in recordings.items() for key, sweep in entry.get("sweeps", {}).items()}
    available = set()
    chosen_levels = []
    for full_key, sweep in sweeps.items():
        try:
            lvl = step_level(sweep)[0]
            available.add(lvl)
            if custom_selection and decisions.get(full_key, {}).get("accepted", False) and lvl < 0 and lvl not in chosen_levels:
                chosen_levels.append(lvl)
        except (ValueError, TypeError, KeyError, IndexError):
            pass
    selected = -200 if selected_current_pA not in available and -200 in available else selected_current_pA
    if custom_selection and chosen_levels:
        levels = np.asarray(sorted(chosen_levels), dtype=float)
    else:
        levels = MSN_LEVELS_PA if msn else np.asarray([selected])
    results, per_recording = {}, {}
    for name, entry in recordings.items():
        local, used = {}, False
        for key, sweep in entry.get("sweeps", {}).items():
            full_key = f"{name}__{key}"
            value = _sweep(sweep, decisions.get(full_key, sweep.get("QC_decision", {})), parameters, levels)
            if not msn and not custom_selection and value["accepted"]:
                if used:
                    value.update(accepted=False, exclusion_reason="Selected-step method uses first accepted sweep per recording")
                used = True
            results[full_key] = local[full_key] = value
        per_recording[name] = dict(summarize_sweeps(local, levels, msn, custom_selection), source=deepcopy(entry.get("source", {})),
                                  sweep_keys=list(local), clock_at_run_start=deepcopy(entry.get("clock_at_run_start", [])))
    return dict(method_version=METHOD_VERSION, parameters=asdict(parameters),
                input_signature=analysis_signature(recordings, cell_type, decisions, selected_current_pA, parameters),
                per_sweep_results=results, per_recording=per_recording,
                summary=summarize_sweeps(results, levels, msn, custom_selection), QC_decisions=deepcopy(decisions),
                assignments={}, units="MOhm", current_denominator="nominal_25pA_level",
                cell_type=cell_type, requested_selected_current_pA=selected_current_pA)


def ensure_resistance(cell, parameters=None, force=False):
    """Return (analysis, origin) without mutating a saved cell or legacy result."""
    properties, meta = cell.get("intrinsic_properties", {}), cell.get("metadata", {})
    saved = properties.get("resistance_analysis", {})
    parameters = parameters_value(parameters if parameters is not None else saved.get("parameters"))
    recordings = cell.get("characterization", {}).get("recordings", {})
    decisions = meta.get("QC_decisions", {}).get("resistance",
        properties.get("membrane_resistance", {}).get("QC_decisions", saved.get("QC_decisions", {})))
    cell_type, selected = meta.get("cell_type", "Other"), meta.get("selected_current_pA", -200)
    compatible = (saved.get("method_version") == METHOD_VERSION and
        saved.get("input_signature") == analysis_signature(recordings, cell_type, decisions, selected, parameters) and
        set(saved.get("per_recording", {})) == set(recordings) and
        all(all(metric in summary for metric in METRICS) for summary in saved.get("per_recording", {}).values()) and
        all(metric in saved.get("summary", {}) for metric in METRICS) and
        set(saved.get("per_sweep_results", {})) == {f"{name}__{key}" for name, rec in recordings.items() for key in rec.get("sweeps", {})} and
        all(all(metric in item for metric in METRICS) and "accepted" in item and "exclusion_reason" in item
            for item in saved.get("per_sweep_results", {}).values()))
    if compatible and not force:
        return deepcopy(saved), "saved"
    result = analyze_resistance(recordings, cell_type, decisions, selected, parameters)
    result["assignments"] = deepcopy(saved.get("assignments", {}))
    return result, "reanalyzed" if saved else "calculated"

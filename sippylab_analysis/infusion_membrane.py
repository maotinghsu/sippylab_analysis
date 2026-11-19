"""Membrane time constant (tau) and membrane capacitance (Cm) characterization."""
from dataclasses import asdict, dataclass
from copy import deepcopy
import hashlib
import json

import numpy as np
from scipy.optimize import curve_fit

from .infusion_intrinsic import MSN_TYPES, MSN_LEVELS_PA, step_level
from .infusion_resistance import (
    ResistanceParameters,
    ensure_resistance,
    analyze_resistance,
    parameters_value as resistance_parameters_value,
)

METHOD_VERSION = "membrane_v1"
METRICS = ("tau_ms", "capacitance_pF")


@dataclass(frozen=True)
class MembraneParameters:
    fit_delay_s: float = .001        # fit start after injection onset (default 1 ms)
    fit_max_s: float = .1            # latest fit end after onset (default 100 ms)
    peak_smoothing_s: float = .001   # locate peak hyperpolarization (default 1 ms moving average)
    min_r_squared: float = .9        # reject if R^2 < min_r_squared
    min_fit_samples: int = 10        # minimum points in fit window

    def validate(self):
        values = np.asarray(list(asdict(self).values()), float)
        if not np.isfinite(values).all():
            raise ValueError("Membrane parameters must be finite")
        if not (0 < self.fit_delay_s < self.fit_max_s):
            raise ValueError("Require 0 < fit delay < fit max (from injection onset)")
        if self.peak_smoothing_s <= 0 or self.peak_smoothing_s >= (self.fit_max_s - self.fit_delay_s):
            raise ValueError("Peak smoothing window must be positive and shorter than the maximum fit range")
        if not (0. <= self.min_r_squared < 1.):
            raise ValueError("Minimum R-squared must be in [0, 1)")
        if self.min_fit_samples < 3:
            raise ValueError("Minimum fit samples must be at least 3")
        return self


def parameters_value(value=None):
    return (value if isinstance(value, MembraneParameters) else MembraneParameters(**(value or {}))).validate()


def _exp_decay(t_rel, v_ss, a, tau):
    """Charging phase exponential decay: V(t) = V_ss + A * exp(-t_rel / tau)."""
    return v_ss + a * np.exp(-t_rel / tau)


def _sweep(sweep, res_sweep, parameters):
    result = dict(
        accepted=False,
        exclusion_reason="",
        warning="",
        QC_decision=deepcopy(res_sweep.get("QC_decision", {}) if res_sweep else {}),
        current_level_pA=np.nan,
        **{metric: np.nan for metric in METRICS},
    )
    if res_sweep is None or not res_sweep.get("accepted", False):
        result["exclusion_reason"] = (
            res_sweep.get("exclusion_reason") if res_sweep else "Sweep not accepted in resistance analysis"
        )
        if res_sweep and "current_level_pA" in res_sweep:
            result["current_level_pA"] = res_sweep["current_level_pA"]
        return result

    try:
        fs = float(sweep["sampling_rate_hz"])
        vm = np.asarray(sweep["vm_mV"], float)
        if not np.isfinite(fs) or fs <= 0 or vm.ndim != 1:
            raise ValueError("Invalid sampling rate or Vm array")
        onset, offset = np.asarray(sweep["injection_window_s"], float)
        if not np.isfinite([onset, offset]).all() or offset <= onset:
            raise ValueError("Invalid injection window")

        start_s = onset + parameters.fit_delay_s
        max_end_s = min(onset + parameters.fit_max_s, offset)
        if start_s >= max_end_s:
            raise ValueError("Fit start is after injection offset or maximum fit window")

        i_start = int(np.ceil(start_s * fs - 1e-8))
        i_max = int(np.ceil(max_end_s * fs - 1e-8))
        if i_start < 0 or i_max > len(vm) or (i_max - i_start) < parameters.min_fit_samples:
            raise ValueError("Incomplete or too-short membrane fit window")

        seg = vm[i_start:i_max]
        if not np.isfinite(seg).all():
            raise ValueError("Nonfinite Vm in membrane fit window")

        smoothing_n = max(1, round(parameters.peak_smoothing_s * fs))
        if smoothing_n > 1:
            kernel = np.ones(smoothing_n) / smoothing_n
            smoothed = np.convolve(seg, kernel, mode="same")
        else:
            smoothed = seg

        level = float(res_sweep.get("current_level_pA", np.nan))
        if not np.isfinite(level) or level == 0:
            raise ValueError("Invalid current level")

        if level < 0:
            extreme_rel = int(np.nanargmin(smoothed))
        else:
            extreme_rel = int(np.nanargmax(smoothed))

        n_fit = extreme_rel + 1
        if n_fit < parameters.min_fit_samples:
            raise ValueError(f"Fewer than {parameters.min_fit_samples} samples before peak deflection")

        vm_fit = seg[:n_fit]
        t_rel = np.arange(n_fit) / fs
        fit_start_s = i_start / fs
        fit_end_s = (i_start + n_fit) / fs

        v_start = float(vm_fit[0])
        v_end = float(vm_fit[-1])
        a_guess = float(v_start - v_end)
        v_ss_guess = float(v_end)

        # 63.2% crossing for initial tau estimate
        v_63 = v_start - 0.632 * a_guess
        if level < 0:
            cross = np.flatnonzero(vm_fit <= v_63)
        else:
            cross = np.flatnonzero(vm_fit >= v_63)

        if len(cross) > 0 and cross[0] > 0:
            tau_guess = float(cross[0] / fs)
        else:
            tau_guess = max(float(t_rel[-1] / 3.0), float(1.0 / fs))

        tau_guess = float(np.clip(tau_guess, 1.0 / fs, max(t_rel[-1], 2.0 / fs)))

        tau_min = float(1.0 / (10.0 * fs))
        tau_max = float(max(10.0 * max(t_rel[-1], 0.05), 1.0))
        if level < 0:
            a_min, a_max = 0.0, 500.0
            a_guess = max(a_guess, 1e-4)
        else:
            a_min, a_max = -500.0, 0.0
            a_guess = min(a_guess, -1e-4)

        v_ss_min = float(min(v_start, v_end) - 100.0)
        v_ss_max = float(max(v_start, v_end) + 100.0)

        popt, _ = curve_fit(
            _exp_decay,
            t_rel,
            vm_fit,
            p0=[v_ss_guess, a_guess, tau_guess],
            bounds=([v_ss_min, a_min, tau_min], [v_ss_max, a_max, tau_max]),
            maxfev=3000,
        )
        v_ss, a_fit, tau = float(popt[0]), float(popt[1]), float(popt[2])

        pred = _exp_decay(t_rel, v_ss, a_fit, tau)
        ss_res = float(np.sum((vm_fit - pred) ** 2))
        ss_tot = float(np.sum((vm_fit - np.mean(vm_fit)) ** 2))
        r_squared = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

        if r_squared < parameters.min_r_squared:
            raise ValueError(f"Fit R-squared ({r_squared:.3f}) below threshold {parameters.min_r_squared}")

        tau_ms = tau * 1000.0
        membrane_r = float(res_sweep.get("membrane_MOhm", np.nan))
        if not np.isfinite(membrane_r) or membrane_r <= 0:
            raise ValueError(f"Membrane resistance Rm ({membrane_r:.2f} MOhm) must be positive for capacitance")

        capacitance_pF = 1000.0 * tau_ms / membrane_r
        if not np.isfinite(capacitance_pF) or capacitance_pF <= 0:
            raise ValueError("Calculated capacitance is non-positive or non-finite")

        baseline_vm = float(res_sweep.get("baseline_mean_mV", np.nan))
        fit_r = 1000.0 * (v_ss - baseline_vm) / level if np.isfinite(baseline_vm) and level != 0 else np.nan

        warning = "Fit window shorter than 3τ" if (fit_end_s - fit_start_s) < 3.0 * tau else ""

        result.update(
            accepted=True,
            tau_ms=tau_ms,
            capacitance_pF=capacitance_pF,
            fit_v_ss_mV=v_ss,
            fit_amplitude_mV=a_fit,
            fit_tau_s=tau,
            r_squared=r_squared,
            fit_start_s=fit_start_s,
            fit_end_s=fit_end_s,
            fit_samples=n_fit,
            fit_sample_indices=np.array([i_start, i_start + n_fit]),
            fit_resistance_MOhm=fit_r,
            membrane_MOhm=membrane_r,
            current_level_pA=level,
            measured_step_pA=res_sweep.get("measured_step_pA", np.nan),
            warning=warning,
            sampling_rate_hz=fs,
            provenance=deepcopy(sweep.get("provenance", {})),
        )
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError) as error:
        result["exclusion_reason"] = str(error)

    return result


def summarize_sweeps(results, levels, msn, custom_selection=False):
    """Equal available-level weights for accepted complete membrane sweeps."""
    selected = [r for r in results.values() if r["accepted"]]
    if not msn and not custom_selection:
        selected = selected[:1]
    valid_levels = [level for level in levels if any(r["current_level_pA"] == level for r in selected)]
    per_level = {
        str(float(level)): {
            metric: float(np.mean([r[metric] for r in selected if r["current_level_pA"] == level]))
            for metric in METRICS
        }
        for level in valid_levels
    }
    return dict(
        {
            metric: float(np.mean([r[metric] for r in per_level.values()])) if per_level else np.nan
            for metric in METRICS
        },
        per_level=per_level,
        current_levels_pA=np.asarray(levels, float),
        missing_levels_pA=np.asarray([v for v in levels if v not in valid_levels], float),
        valid_level_count=len(valid_levels),
        expected_level_count=len(levels),
        accepted_sweep_count=len(selected),
        rejected_sweep_count=sum(not r["accepted"] for r in results.values()),
        reason="" if selected else "No accepted complete membrane sweeps",
        aggregation="equal_level_means" if (msn or custom_selection) else "first_accepted_selected_step",
    )


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def analysis_signature(resistance_signature, resistance_parameters, parameters):
    value = dict(
        resistance_signature=resistance_signature,
        resistance_parameters=resistance_parameters,
        parameters=asdict(parameters),
        method_version=METHOD_VERSION,
    )
    return hashlib.sha256(json.dumps(value, default=_json_value, sort_keys=True).encode()).hexdigest()


def analyze_membrane(recordings, cell_type, resistance_analysis, parameters=None):
    parameters = parameters_value(parameters)
    res_per_sweep = resistance_analysis.get("per_sweep_results", {})
    res_summary = resistance_analysis.get("summary", {})
    levels = res_summary.get("current_levels_pA", MSN_LEVELS_PA)
    msn = cell_type.strip().lower() in MSN_TYPES
    decisions = resistance_analysis.get("QC_decisions", {})
    custom_selection = any(isinstance(d, dict) and d.get("user_selected") for d in decisions.values())

    results, per_recording = {}, {}
    for name, entry in recordings.items():
        local, used = {}, False
        for key, sweep in entry.get("sweeps", {}).items():
            full_key = f"{name}__{key}"
            res_sweep = res_per_sweep.get(full_key)
            value = _sweep(sweep, res_sweep, parameters)
            if not msn and not custom_selection and value["accepted"]:
                if used:
                    value.update(
                        accepted=False,
                        exclusion_reason="Selected-step method uses first accepted sweep per recording",
                    )
                used = True
            results[full_key] = local[full_key] = value
        per_recording[name] = dict(
            summarize_sweeps(local, levels, msn, custom_selection),
            source=deepcopy(entry.get("source", {})),
            sweep_keys=list(local),
            clock_at_run_start=deepcopy(entry.get("clock_at_run_start", [])),
        )

    return dict(
        method_version=METHOD_VERSION,
        parameters=asdict(parameters),
        resistance_input_signature=resistance_analysis.get("input_signature", ""),
        resistance_parameters=deepcopy(resistance_analysis.get("parameters", {})),
        input_signature=analysis_signature(
            resistance_analysis.get("input_signature", ""),
            resistance_analysis.get("parameters", {}),
            parameters,
        ),
        per_sweep_results=results,
        per_recording=per_recording,
        summary=summarize_sweeps(results, levels, msn, custom_selection),
        QC_decisions=deepcopy(decisions),
        assignments={},
        units=dict(tau_ms="ms", capacitance_pF="pF"),
        cell_type=cell_type,
        capacitance_definition="Cm_pF = 1000 * tau_ms / membrane_MOhm (resistance_v1, same sweep)",
    )


def ensure_membrane(cell, parameters=None, resistance=None, force=False):
    """Return (analysis, origin) without mutating saved cell or legacy results."""
    properties, meta = cell.get("intrinsic_properties", {}), cell.get("metadata", {})
    saved = properties.get("membrane_analysis", {})
    parameters = parameters_value(parameters if parameters is not None else saved.get("parameters"))
    recordings = cell.get("characterization", {}).get("recordings", {})
    cell_type = meta.get("cell_type", "Other")

    if resistance is None:
        resistance, _ = ensure_resistance(cell)

    expected_sig = analysis_signature(
        resistance.get("input_signature", ""),
        resistance.get("parameters", {}),
        parameters,
    )

    compatible = (
        saved.get("method_version") == METHOD_VERSION
        and saved.get("input_signature") == expected_sig
        and set(saved.get("per_recording", {})) == set(recordings)
        and all(all(metric in summary for metric in METRICS) for summary in saved.get("per_recording", {}).values())
        and all(metric in saved.get("summary", {}) for metric in METRICS)
        and set(saved.get("per_sweep_results", {}))
        == {f"{name}__{key}" for name, rec in recordings.items() for key in rec.get("sweeps", {})}
        and all(
            all(metric in item for metric in METRICS) and "accepted" in item and "exclusion_reason" in item
            for item in saved.get("per_sweep_results", {}).values()
        )
    )

    if compatible and not force:
        return deepcopy(saved), "saved"

    result = analyze_membrane(recordings, cell_type, resistance, parameters)
    result["assignments"] = deepcopy(saved.get("assignments", {}))
    return result, "reanalyzed" if saved else "calculated"

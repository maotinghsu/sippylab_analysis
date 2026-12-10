"""Band power from individual spectral windows, without temporal smoothing."""
import json

import numpy as np
from scipy.integrate import trapezoid

from .infusion_group_identity import trial_fields, contributing_mice
from .infusion_group_spectral import finite_mean


def power_series(spectrum, parameters):
    """Integrate each complete Hann periodogram independently in physical units."""
    values = trapezoid(spectrum["bin_psd"], spectrum["bin_frequency_hz"], axis=0)
    valid = np.isfinite(spectrum["bin_psd"]).all(axis=0)
    values[~valid] = np.nan
    times = spectrum["time_s"].copy()
    width = spectrum["effective_window_s"]
    return dict(time_s=times, start_s=times-width/2, end_s=times+width/2,
        window_s=spectrum["window_s"], effective_window_s=width, step_s=spectrum["step_s"],
        power_low_hz=parameters.bin_power_low_hz, power_high_hz=parameters.bin_power_high_hz,
        power_units=spectrum["power_units"], power=values,
        reason=["" if ok else spectrum["bin_power_reason"] or "Incomplete spectral window" for ok in valid],
        coverage=valid.astype(float), smoothing="none", normalization="none",
        input_signal=spectrum.get("input_signal", "recorded"),
        ap_removal_applied=bool(spectrum.get("ap_removal_applied", False)),
        lfp_filter_applied=bool(spectrum.get("lfp_filter_applied", False)))


def build_power_groups(units, signal):
    members = [r for repeats in units.values() for r in repeats
               if "power_series" in r["signals"][signal]]
    if not members:
        return {}
    first = members[0]["signals"][signal]["power_series"]
    settings = ("window_s", "step_s", "power_low_hz", "power_high_hz", "power_units")
    if any(any(r["signals"][signal]["power_series"][k] != first[k] for k in settings) for r in members):
        raise ValueError("Cannot group different power window or frequency-band settings")
    first_input = first.get("input_signal", "recorded")
    first_ap = bool(first.get("ap_removal_applied", False))
    first_lfp = bool(first.get("lfp_filter_applied", False))
    if any(r["signals"][signal]["power_series"].get("input_signal", "recorded") != first_input
           or bool(r["signals"][signal]["power_series"].get("ap_removal_applied", False)) != first_ap
           for r in members):
        raise ValueError("Cannot group power series with different Vm AP-removal settings")
    times = np.unique(np.concatenate([r["signals"][signal]["power_series"]["time_s"] for r in members]))
    results = []
    for unit, repeats in sorted(units.items()):
        values = []
        for record in repeats:
            series = record["signals"][signal].get("power_series")
            if series is None:
                continue
            aligned = np.full(len(times), np.nan)
            aligned[np.searchsorted(times, series["time_s"])] = series["power"]
            values.append(aligned)
        if not values:
            continue
        item = dict(unit=list(unit), mouse_id=unit[0], values=finite_mean(values),
                    contributing_recordings=np.isfinite(values).sum(axis=0))
        if signal == "lfp":
            item.update(trial_fields(repeats[0]["metadata"]))
        results.append(item)
    matrix = np.asarray([u["values"] for u in results])
    count = np.isfinite(matrix).sum(axis=0)
    mean = finite_mean(matrix)
    squared = np.where(np.isfinite(matrix), (matrix-mean)**2, 0.).sum(axis=0)
    sem = np.sqrt(np.divide(squared, count*(count-1), out=np.full(len(times), np.nan), where=count > 1))
    return dict({k: first[k] for k in settings}, time_s=times, units=results, mean=mean, sem=sem,
                contributing_units=count, contributing_mice=contributing_mice([u["unit"] for u in results], np.isfinite(matrix)),
                smoothing="none", normalization="none", input_signal=first_input,
                ap_removal_applied=first_ap, lfp_filter_applied=first_lfp)


def export_power_tables(result):
    recordings, units, groups = [], [], []
    for record in result["records"]:
        meta = record["metadata"]
        identity = {key: meta.get(key) for key in ("path", "mouse_id", "recording_date", "raw_cell_id",
                    "session_id", "treatment", "dose_mg_kg", "cell_type", "vm_region", "lfp_region", "trial_id", "trial_label")}
        for signal, item in record["signals"].items():
            series = item.get("power_series")
            if series is None:
                continue
            for i in range(len(series["time_s"])):
                recordings.append(dict(identity, signal=signal,
                    **{k: v[i] if isinstance(v, (list, np.ndarray)) else v for k, v in series.items()}))
    for group in result["groups"]:
        series = group.get("power_series")
        if not series:
            continue
        identity = {key: group[key] for key in ("signal", "treatment", "dose_mg_kg", "region", "cell_type", "unit_type")}
        identity.update({key: series[key] for key in ("window_s", "step_s", "power_low_hz", "power_high_hz",
            "power_units", "smoothing", "normalization", "input_signal", "ap_removal_applied", "lfp_filter_applied")})
        for i, time in enumerate(series["time_s"]):
            groups.append(dict(identity, time_s=time,
                **{k: series[k][i] for k in ("mean", "sem", "contributing_units", "contributing_mice")}))
            for unit in series["units"]:
                units.append(dict(identity, time_s=time, unit=json.dumps(unit["unit"]), mouse_id=unit["mouse_id"],
                    trial_id=unit.get("trial_id", ""), trial_label=unit.get("trial_label", ""),
                    power=unit["values"][i], contributing_recordings=unit["contributing_recordings"][i]))
    return dict(power_recordings=recordings, power_units=units, power_groups=groups)

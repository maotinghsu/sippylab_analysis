"""Cell-weighted, selectable resistance comparisons from characterization tests."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone

import h5py
import numpy as np
from matplotlib.figure import Figure
from scipy.stats import mannwhitneyu, wilcoxon

from .infusion_dataset import SUPPORTED_SCHEMAS, _read_node, load_dataset, save_dataset
from .infusion_figure_interactive import (format_sample_size, format_unit_identity,
    tag_unit_line, tag_unit_scatter)
from .infusion_group_traces import check_source
from .infusion_group_membership import (GroupExclusions, cell_identity, group_regions,
                                        has_valid_group_metadata, is_explicit_none_value)
from .infusion_resistance import ResistanceParameters, METRICS, ensure_resistance, parameters_value
from .infusion_membrane import (
    METRICS as MEMBRANE_METRICS,
    MembraneParameters,
    ensure_membrane,
    parameters_value as membrane_parameters_value,
    _exp_decay,
)
from .video_storage import check_cancel

GROUP_FIELDS = ("treatment", "dose_mg_kg", "cell_type", "region", "period")
ASSIGNMENT_FIELDS = ("treatment", "dose_mg_kg", "period", "recording_date")
GROUP_METRICS = (*METRICS, *MEMBRANE_METRICS)
METRIC_UNITS = {
    "series_MOhm": "MΩ",
    "total_MOhm": "MΩ",
    "membrane_MOhm": "MΩ",
    "tau_ms": "ms",
    "capacitance_pF": "pF",
}
METRIC_LABELS = {
    "series_MOhm": "Series resistance (MΩ)",
    "total_MOhm": "Total resistance (MΩ)",
    "membrane_MOhm": "Membrane resistance (MΩ)",
    "tau_ms": "Membrane time constant τ (ms)",
    "capacitance_pF": "Membrane capacitance Cm (pF)",
}


def recording_identity(row):
    return tuple(str(row[k]) for k in ("path", "raw_cell_id", "recording_id"))


def _read(parent, name, default=None):
    return _read_node(parent[name]) if parent is not None and name in parent else ({} if default is None else default)


def _date(clock):
    try:
        values = np.asarray(clock).ravel()
        return datetime(*[int(v) for v in values[:3]]).date().isoformat() if len(values) >= 3 else ""
    except (TypeError, ValueError):
        return ""


def discover_resistance_rows(catalog, log=lambda message: None, cancel=lambda: False):
    """Read recording names and small metadata only, once per dataset/cell."""
    by_cell, rows, revisions = defaultdict(list), [], defaultdict(set)
    for row in catalog:
        if row.get("raw_cell_id") is not None:
            by_cell[(row["path"], row["raw_cell_id"])].append(row)
            revisions[cell_identity(row)].add(row["path"])
    for (path, raw), refs in by_cell.items():
        check_cancel(cancel)
        source = refs[0]
        check_source(source)
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("schema_version") not in SUPPORTED_SCHEMAS:
                raise ValueError("Select a saved infusion intermediate")
            cell = handle[f"cells/{raw}"]
            recordings = cell.get("characterization/recordings")
            assigned = _read(cell.get("intrinsic_properties/resistance_analysis"), "assignments")
            saved_res_params = (_read(cell.get("intrinsic_properties/resistance_analysis"), "parameters")
                                or _read(cell.get("metadata"), "resistance_parameters"))
            saved_mem_params = (_read(cell.get("intrinsic_properties/membrane_analysis"), "parameters")
                                or _read(cell.get("metadata"), "membrane_parameters"))
            conditions = {(str(r["treatment"]), str(r["dose_mg_kg"])) for r in refs}
            dates = {str(r.get("recording_date", "")) for r in refs if r.get("recording_date")}
            for name in recordings or ():
                recording = recordings[name]
                date = _date(_read(recording, "clock_at_run_start", [])) or (next(iter(dates)) if len(dates) == 1 else "")
                condition = next(iter(conditions)) if len(conditions) == 1 else ("", "")
                explicit_none = (
                    (bool(str(condition[0] or "").strip()) and is_explicit_none_value(condition[0]))
                    or (bool(str(source.get("vm_region") or "").strip()) and is_explicit_none_value(source.get("vm_region")))
                    or (bool(str(source.get("cell_type") or "").strip()) and is_explicit_none_value(source.get("cell_type")))
                )
                row = dict(source, recording_id=name, recording_date=date,
                    treatment=condition[0], dose_mg_kg=condition[1], period="Characterization",
                    included=(not explicit_none) and all(len(revisions[cell_identity(ref)]) == 1 for ref in refs))
                row.update({k: v for k, v in assigned.get(name, {}).items() if k in ASSIGNMENT_FIELDS})
                if isinstance(saved_res_params, dict) and saved_res_params:
                    row["saved_resistance_parameters"] = deepcopy(saved_res_params)
                if isinstance(saved_mem_params, dict) and saved_mem_params:
                    row["saved_membrane_parameters"] = deepcopy(saved_mem_params)
                rows.append(row)
            if not recordings:
                log(f"No stored characterization recordings: {source['mouse_id']} / {raw}")
        check_source(source)
    return rows


def validate_rows(rows):
    selected, identities, revisions = [], set(), {}
    for source in rows:
        if not source.get("included", True) or source.get("raw_cell_id") is None:
            continue
        row = dict(source)
        identity = recording_identity(row)
        if identity in identities:
            continue
        identities.add(identity)
        for field in ("treatment", "period", "recording_date", "cell_type", "vm_region"):
            if not str(row.get(field, "")).strip():
                raise ValueError(f"Assign {field} for {row['mouse_id']} / {row['raw_cell_id']} / {row['recording_id']}")
        try:
            datetime.strptime(row["recording_date"], "%Y-%m-%d")
            dose = float(row["dose_mg_kg"])
        except (ValueError, TypeError):
            raise ValueError("Resistance assignments require date YYYY-MM-DD and numeric dose") from None
        if not np.isfinite(dose) or dose < 0:
            raise ValueError("Resistance dose must be finite and nonnegative")
        row["dose_mg_kg"] = format(dose, "g")
        # A physical cell cannot be assembled from competing saved revisions.
        revision_key = cell_identity(row)
        if revision_key in revisions and revisions[revision_key] != row["path"]:
            raise ValueError(f"Select only one saved dataset revision for cell {revision_key}: "
                             f"{revisions[revision_key]} and {row['path']}")
        revisions[revision_key] = row["path"]
        selected.append(row)
    if not selected:
        raise ValueError("Select at least one patched characterization recording")
    return selected


def load_resistance_cell(row, cancel=lambda: False):
    check_cancel(cancel)
    check_source(row)
    with h5py.File(row["path"], "r") as handle:
        if handle.attrs.get("schema_version") not in SUPPORTED_SCHEMAS:
            raise ValueError("Select a saved infusion intermediate")
        cell = handle[f"cells/{row['raw_cell_id']}"]
        result = dict(metadata=_read(cell, "metadata"), characterization=_read(cell, "characterization"),
                      intrinsic_properties={name: _read(cell.get("intrinsic_properties"), name)
                          for name in ("resistance_analysis", "membrane_resistance", "membrane_analysis")})
    check_cancel(cancel)
    check_source(row)
    return result


def build_resistance_groups(records):
    pools = defaultdict(lambda: defaultdict(list))
    for record in records:
        row = record["metadata"]
        if record["group_exclusion_reason"] or not has_valid_group_metadata(row, "vm"):
            continue
        for region in group_regions(row, "vm"):
            key = (row["treatment"], row["dose_mg_kg"], row["cell_type"], region, row["period"])
            pools[key][cell_identity(row)].append(record)
    groups = []
    for key, cells in sorted(pools.items()):
        units = []
        for unit, repeats in sorted(cells.items()):
            # Require a complete resistance triplet so Rm = Rt - Rs also holds in means.
            valid = [r for r in repeats if all(np.isfinite(r["summary"].get(m, np.nan)) for m in METRICS)]
            if valid:
                unit_dict = dict(unit=list(unit), mouse_id=unit[0], recording_count=len(valid),
                    **{m: float(np.mean([r["summary"][m] for r in valid])) for m in METRICS})
                for m in MEMBRANE_METRICS:
                    m_vals = [r["summary"][m] for r in valid if np.isfinite(r["summary"].get(m, np.nan))]
                    unit_dict[m] = float(np.mean(m_vals)) if m_vals else np.nan
                units.append(unit_dict)
        summary = {}
        for m in GROUP_METRICS:
            m_vals = [u[m] for u in units if np.isfinite(u.get(m, np.nan))]
            summary[m] = dict(
                mean=float(np.mean(m_vals)) if m_vals else np.nan,
                sem=float(np.std(m_vals, ddof=1) / np.sqrt(len(m_vals))) if len(m_vals) > 1 else np.nan,
            )
        groups.append(dict(zip(GROUP_FIELDS, key), units=units, summary=summary, n=len(units),
                           mouse_count=len({u["mouse_id"] for u in units})))
    return groups


def analyze_resistance_rows(rows, parameters=None, force=False, group_exclusions=None,
                            log=lambda message: None, cancel=lambda: False,
                            membrane_parameters=None):
    explicit_res = parameters_value(parameters) if parameters is not None else None
    explicit_mem = membrane_parameters_value(membrane_parameters) if membrane_parameters is not None else None
    selected = validate_rows(rows)
    exclusions = GroupExclusions.from_value(group_exclusions)
    caches, records = {}, []
    for row in selected:
        check_cancel(cancel)
        key = row["path"], row["raw_cell_id"]
        if key not in caches:
            cell = load_resistance_cell(row, cancel)
            analysis, origin = ensure_resistance(cell, explicit_res, force)
            mem_analysis, mem_origin = ensure_membrane(cell, explicit_mem, resistance=analysis, force=force)
            caches[key] = dict(metadata=dict(row), analysis=analysis, origin=origin,
                               membrane_analysis=mem_analysis, membrane_origin=mem_origin)
            log(f"Resistance {origin}, Membrane {mem_origin}: {row['mouse_id']} / cell {row['raw_cell_id']}")
        cached = caches[key]
        analysis = cached["analysis"]
        mem_analysis = cached["membrane_analysis"]
        analysis["assignments"][row["recording_id"]] = {k: row[k] for k in ASSIGNMENT_FIELDS}
        mem_analysis["assignments"][row["recording_id"]] = {k: row[k] for k in ASSIGNMENT_FIELDS}
        summary = analysis["per_recording"].get(row["recording_id"])
        mem_rec = mem_analysis["per_recording"].get(row["recording_id"], {})
        if summary is None:
            raise ValueError("Characterization selection changed; reload resistance recordings")
        rec_summary = deepcopy(summary)
        for m in MEMBRANE_METRICS:
            rec_summary[m] = mem_rec.get(m, np.nan)
        rec_summary["membrane_valid_levels"] = mem_rec.get("valid_level_count", 0)
        rec_summary["membrane_reason"] = mem_rec.get("reason", "")
        records.append(dict(metadata=row, summary=rec_summary, origin=cached["origin"],
            membrane_origin=cached["membrane_origin"],
            group_exclusion_reason=exclusions.reason(row, "vm"),
            sweeps={k: v for k, v in analysis["per_sweep_results"].items() if k in summary["sweep_keys"]},
            membrane_sweeps={k: v for k, v in mem_analysis["per_sweep_results"].items() if k in summary["sweep_keys"]}))
        check_source(row)
    first_cache = next(iter(caches.values()), None)
    used_res = (asdict(explicit_res) if explicit_res is not None else deepcopy(
        first_cache["analysis"].get("parameters", asdict(ResistanceParameters())) if first_cache else asdict(ResistanceParameters())
    ))
    used_mem = (asdict(explicit_mem) if explicit_mem is not None else deepcopy(
        first_cache["membrane_analysis"].get("parameters", asdict(MembraneParameters())) if first_cache else asdict(MembraneParameters())
    ))
    return dict(parameters=used_res, membrane_parameters=used_mem,
        selection=deepcopy(rows), records=records,
        groups=build_resistance_groups(records), comparisons=[], cell_analyses=list(caches.values()),
        group_exclusions=asdict(exclusions), methods=dict(units=METRIC_UNITS, statistical_unit="mouse/date/raw-cell",
            repeats="Mean within cell/condition/period; equal cell weights", comparison="User-selected contrasts only",
            independent_test="Two-sided Mann-Whitney U", paired_test="Two-sided Wilcoxon signed-rank",
            adjustment="none (unadjusted)", source="characterization recordings; never infusion Vm without current",
            tau="Single-exponential fit of charging phase from onset+delay to peak deflection",
            capacitance="Cm_pF = 1000 * tau_ms / membrane_MOhm (resistance_v1 Rm of same sweep)"))


def group_label(group):
    return f"{group['treatment']} {group['dose_mg_kg']} mg/kg | {group['cell_type']} | {group['region']} | {group['period']}"


def compare_resistance_groups(first, second, metric, paired=False):
    if metric not in GROUP_METRICS:
        raise ValueError(f"Choose from {', '.join(GROUP_METRICS)}")
    if all(first[k] == second[k] for k in GROUP_FIELDS):
        raise ValueError("Choose two different resistance groups or periods")
    a = {tuple(u["unit"]): u for u in first["units"] if np.isfinite(u.get(metric, np.nan))}
    b = {tuple(u["unit"]): u for u in second["units"] if np.isfinite(u.get(metric, np.nan))}
    shared = sorted(a.keys() & b.keys())
    result = dict(first={k: first[k] for k in GROUP_FIELDS}, second={k: second[k] for k in GROUP_FIELDS},
        metric=metric, paired=paired, statistic=np.nan, p_value=np.nan, adjustment="none (unadjusted)",
        test="Two-sided Wilcoxon signed-rank" if paired else "Two-sided Mann-Whitney U",
        shared_cells=[list(u) for u in shared], pairs=[], first_values=[], second_values=[])
    if paired:
        result["pairs"] = [dict(unit=list(u), first=a[u][metric], second=b[u][metric], delta=b[u][metric]-a[u][metric]) for u in shared]
        left, right = [a[u][metric] for u in shared], [b[u][metric] for u in shared]
        first_units = [list(u) for u in shared]
        second_units = [list(u) for u in shared]
    else:
        left, right = [u[metric] for u in a.values()], [u[metric] for u in b.values()]
        first_units = [list(u) for u in a.keys()]
        second_units = [list(u) for u in b.keys()]
    result.update(first_values=left, second_values=right, first_units=first_units, second_units=second_units,
        n_first=len(left), n_second=len(right),
        mouse_count_first=len({u[0] for u in (shared if paired else a)}),
        mouse_count_second=len({u[0] for u in (shared if paired else b)}),
        metric_units=METRIC_UNITS.get(metric, ""))
    delta = np.asarray(right)-np.asarray(left) if paired else np.array([])
    diff = float(np.mean(right)-np.mean(left)) if left and right else np.nan
    sem = float(np.std(delta, ddof=1)/np.sqrt(len(delta))) if len(delta) > 1 else np.nan
    result["difference_second_minus_first"] = diff
    result["delta_sem"] = sem
    if metric.endswith("_MOhm") or metric in METRICS:
        result["difference_second_minus_first_MOhm"] = diff
        result["delta_sem_MOhm"] = sem
    if shared and not paired:
        result["test_status"] = "Groups share cells; independent test unavailable"
    elif min(len(left), len(right)) < 2:
        result["test_status"] = "Insufficient cells (need at least 2 per group or 2 complete pairs)"
    elif paired and np.all(delta == 0):
        result.update(statistic=0., p_value=1., test_status="ok")
    else:
        test = wilcoxon(left, right, alternative="two-sided") if paired else mannwhitneyu(left, right, alternative="two-sided", method="auto")
        result.update(statistic=float(test.statistic), p_value=float(test.pvalue), test_status="ok")
    return result


def validate_result_sources(result):
    for cached in result["cell_analyses"]:
        check_source(cached["metadata"])


def resistance_figure(result, kind, index=0):
    fig = Figure(figsize=(10, 6), constrained_layout=True)
    if kind == "comparison":
        comparison = result["comparisons"][index]
        ax = fig.subplots()
        metric_unit = METRIC_UNITS.get(comparison["metric"], "")
        for pair in comparison["pairs"]:
            p_line, = ax.plot([0, 1], [pair["first"], pair["second"]], "o-", color=".65", linewidth=.7)
            extra = (
                f"First: {pair['first']:.4g} {metric_unit}, Second: {pair['second']:.4g} {metric_unit} "
                f"(Δ = {pair['delta']:+.4g} {metric_unit})"
            )
            tag_unit_line(p_line, format_unit_identity(pair["unit"], "cell", extra=extra),
                          individual=True, default_visible=True)
        for x, side in enumerate(("first", "second")):
            values = comparison[side+"_values"]
            units_list = comparison.get(side+"_units") or [p["unit"] for p in comparison["pairs"]]
            n_u = int(comparison.get("n_"+side, len(values)))
            n_m = int(comparison.get("mouse_count_"+side, len({u[0] for u in units_list if u})))
            sample_text = format_sample_size(n_u, "cell", n_m)
            cond_lbl = f"{group_label(comparison[side])} ({sample_text})"
            sc = ax.scatter(np.full(len(values), x), values, s=25, alpha=.75, label=cond_lbl)
            if units_list and len(units_list) == len(values):
                hover_labels = [
                    format_unit_identity(
                        u_id,
                        "cell",
                        extra=f"{group_label(comparison[side])}\n{comparison['metric']}: {val:.4g} {metric_unit}",
                    )
                    for u_id, val in zip(units_list, values)
                ]
                tag_unit_scatter(sc, hover_labels, individual=True, default_visible=True)
            if values:
                sem = np.std(values, ddof=1)/np.sqrt(len(values)) if len(values) > 1 else 0.
                ax.errorbar(x, np.mean(values), yerr=sem, fmt="ks", capsize=5)
        ax.set(xticks=[0, 1], xticklabels=[group_label(comparison[s]).replace(" | ", "\n") for s in ("first", "second")],
               ylabel=METRIC_LABELS.get(comparison["metric"], comparison["metric"]))
        ax.legend(fontsize="x-small")
        text = f"p={comparison['p_value']:.4g} (unadjusted)" if np.isfinite(comparison["p_value"]) else comparison["test_status"]
        ax.set_title(f"{comparison['test']} | {text}\nN={comparison['n_first']} / {comparison['n_second']} cells; mean ± SEM")
        return fig
    data = result["groups" if kind == "group" else "records"][index]
    axes = fig.subplots(2, 3)
    flat_axes = axes.flatten()
    for i, metric in enumerate(GROUP_METRICS):
        ax = flat_axes[i]
        if kind == "group":
            valid_units = [u for u in data["units"] if np.isfinite(u.get(metric, np.nan))]
            values = [u[metric] for u in valid_units]
            n_u = len(values)
            n_m = len({u["unit"][0] for u in valid_units if u.get("unit")})
            sample_text = format_sample_size(n_u, "cell", n_m)
            metric_unit = METRIC_UNITS.get(metric, "")
            sc = ax.scatter(np.arange(len(values)), values)
            if valid_units:
                hover_labels = [
                    format_unit_identity(u, "cell", extra=f"{metric}: {u[metric]:.4g} {metric_unit}")
                    for u in valid_units
                ]
                tag_unit_scatter(sc, hover_labels, individual=True, default_visible=True)
            mean_lbl = f"Mean ± SEM ({sample_text})" if n_u > 1 else f"Mean ({sample_text})"
            if values and np.isfinite(data["summary"][metric]["mean"]):
                m_mean = data["summary"][metric]["mean"]
                m_sem = data["summary"][metric]["sem"]
                ax.axhline(m_mean, color="black", label=mean_lbl)
                if len(values) > 1 and np.isfinite(m_sem):
                    ax.axhspan(m_mean-m_sem, m_mean+m_sem, color="black", alpha=.1)
            else:
                ax.plot([], [], color="black", label=mean_lbl)
            ax.set_xlabel("Cell index")
            ax.legend(fontsize="x-small")
        else:
            sweeps = list(data["sweeps"].values())
            mem_sweeps = data.get("membrane_sweeps", {})
            valid = []
            for k, s in data["sweeps"].items():
                if metric in METRICS:
                    if s.get("accepted"):
                        valid.append((s.get("current_level_pA", np.nan), s.get(metric, np.nan)))
                else:
                    ms = mem_sweeps.get(k, {})
                    if ms.get("accepted"):
                        valid.append((ms.get("current_level_pA", np.nan), ms.get(metric, np.nan)))
            if valid:
                xs, ys = zip(*valid)
                ax.scatter(xs, ys)
            value = data["summary"].get(metric, np.nan)
            if np.isfinite(value):
                ax.axhline(value, color="black", label="Recording summary")
            ax.set_xlabel("Current step (pA)")
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
    flat_axes[5].axis("off")
    if kind == "group":
        title = f"{group_label(data)}\nN={data['n']} cells; {data['mouse_count']} mice"
    else:
        row = data["metadata"]
        reason = data["group_exclusion_reason"] or data["summary"].get("reason") or data["summary"].get("membrane_reason") or ""
        title = f"{row['mouse_id']} / {row['recording_date']} / cell {row['raw_cell_id']} / {row['recording_id']}\n{row['period']} | {data['origin']} | {reason}"
    fig.suptitle(title)
    return fig


def sweep_figure(row, sweep_key, analysis, cancel=lambda: False, membrane_analysis=None):
    cell = load_resistance_cell(row, cancel)
    entry = cell["characterization"]["recordings"][row["recording_id"]]
    prefix = row["recording_id"]+"__"
    sweep = entry["sweeps"][sweep_key[len(prefix):]]
    measured = analysis["per_sweep_results"][sweep_key]
    mem_measured = {}
    if membrane_analysis is not None and "per_sweep_results" in membrane_analysis:
        mem_measured = membrane_analysis["per_sweep_results"].get(sweep_key, {})
    elif "membrane_analysis" in cell.get("intrinsic_properties", {}):
        mem_measured = cell["intrinsic_properties"]["membrane_analysis"].get("per_sweep_results", {}).get(sweep_key, {})
    fs = float(sweep["sampling_rate_hz"])
    fig = Figure(figsize=(10, 6), constrained_layout=True)
    axes = fig.subplots(2, 1, sharex=True)
    for ax, field, label in zip(axes, ("vm_mV", "current_pA"), ("Vm (mV)", "Current (pA)")):
        values = np.asarray(sweep[field])
        line, = ax.plot(np.arange(len(values))/fs, values, color="black", linewidth=.6)
        line.get_path().should_simplify = False
        for bounds, color in (("baseline_samples", "tab:blue"), ("total_samples", "green")):
            if bounds in measured:
                ax.axvspan(*(np.asarray(measured[bounds])/fs), color=color, alpha=.15)
        if "series_time_s" in measured:
            ax.axvline(measured["series_time_s"], color="magenta", linestyle="--", linewidth=.8)
        if "fit_sample_indices" in mem_measured:
            ax.axvspan(*(np.asarray(mem_measured["fit_sample_indices"])/fs), color="orange", alpha=.15)
        ax.set_ylabel(label)
    if "series_voltage_mV" in measured:
        axes[0].plot(measured["series_time_s"], measured["series_voltage_mV"], "mo")
    if mem_measured.get("accepted"):
        n_fit = int(mem_measured.get("fit_samples", 0))
        t_fit = (mem_measured["fit_sample_indices"][0] + np.arange(n_fit)) / fs
        t_rel = np.arange(n_fit) / fs
        v_fit = _exp_decay(t_rel, mem_measured["fit_v_ss_mV"], mem_measured["fit_amplitude_mV"], mem_measured["fit_tau_s"])
        fit_line, = axes[0].plot(t_fit, v_fit, color="tab:orange", linewidth=1.2, label="τ fit")
        fit_line.get_path().should_simplify = False
    title_parts = [f"{m.split('_')[0]}: {measured[m]:.3f} MΩ" for m in METRICS if np.isfinite(measured.get(m, np.nan))]
    if mem_measured.get("accepted"):
        title_parts.append(f"τ: {mem_measured['tau_ms']:.2f} ms")
        title_parts.append(f"Cm: {mem_measured['capacitance_pF']:.1f} pF (R²={mem_measured['r_squared']:.3f})")
    warning_text = measured.get("warning") or mem_measured.get("warning", "")
    axes[0].set_title(f"{row['mouse_id']} / cell {row['raw_cell_id']} / {sweep_key}\n"
        + " | ".join(title_parts)
        + "\n" + (measured["exclusion_reason"] or mem_measured.get("exclusion_reason") or warning_text))
    axes[-1].set_xlabel("Time from sweep start (s); blue: baseline, green: total window, magenta: series sample, orange: τ fit")
    return fig


def export_resistance_tables(result):
    recordings, sweeps, units, groups, comparisons, pairs = [], [], [], [], [], []
    identity_fields = ("path", "mouse_id", "raw_cell_id", "recording_date", "recording_id", "treatment", "dose_mg_kg", "cell_type", "vm_region", "period")
    for record in result["records"]:
        identity = {k: record["metadata"][k] for k in identity_fields}
        recordings.append(dict(identity, origin=record["origin"], membrane_origin=record.get("membrane_origin", ""),
            group_exclusion_reason=record["group_exclusion_reason"],
            **{k: record["summary"][k] for k in (*GROUP_METRICS, "valid_level_count", "expected_level_count", "accepted_sweep_count", "reason")},
            membrane_valid_levels=record["summary"].get("membrane_valid_levels", 0),
            membrane_reason=record["summary"].get("membrane_reason", "")))
        mem_sweeps = record.get("membrane_sweeps", {})
        for key, value in record["sweeps"].items():
            ms = mem_sweeps.get(key, {})
            sweeps.append(dict(identity, sweep=key, **{k: value.get(k, np.nan) for k in
                (*METRICS, "accepted", "exclusion_reason", "warning", "current_level_pA", "measured_step_pA", "series_time_s", "baseline_mean_mV", "total_mean_mV")},
                tau_ms=ms.get("tau_ms", np.nan), capacitance_pF=ms.get("capacitance_pF", np.nan),
                r_squared=ms.get("r_squared", np.nan), fit_start_s=ms.get("fit_start_s", np.nan),
                fit_end_s=ms.get("fit_end_s", np.nan), fit_resistance_MOhm=ms.get("fit_resistance_MOhm", np.nan),
                membrane_accepted=ms.get("accepted", False),
                membrane_exclusion_reason=ms.get("exclusion_reason", ""),
                membrane_warning=ms.get("warning", "")))
    for i, group in enumerate(result["groups"]):
        identity = dict(group_id=i, **{k: group[k] for k in GROUP_FIELDS})
        for unit in group["units"]:
            units.append(dict(identity, mouse_id=unit["unit"][0], recording_date=unit["unit"][1], raw_cell_id=unit["unit"][2],
                              recording_count=unit["recording_count"], **{k: unit.get(k, np.nan) for k in GROUP_METRICS}))
        for metric in GROUP_METRICS:
            groups.append(dict(identity, metric=metric, units=METRIC_UNITS.get(metric, ""),
                               n=group["n"], mouse_count=group["mouse_count"], **group["summary"][metric]))
    for i, comparison in enumerate(result["comparisons"]):
        comparisons.append(dict(comparison_id=i, first=group_label(comparison["first"]), second=group_label(comparison["second"]),
            units=comparison.get("metric_units", ""),
            **{k: v for k, v in comparison.items() if k not in {"first", "second", "pairs", "first_values", "second_values", "first_units", "second_units", "shared_cells"}}))
        for pair in comparison["pairs"]:
            pairs.append(dict(comparison_id=i, mouse_id=pair["unit"][0], recording_date=pair["unit"][1], raw_cell_id=pair["unit"][2],
                              metric=comparison["metric"], units=comparison.get("metric_units", ""),
                              first_value=pair["first"], second_value=pair["second"], delta=pair["delta"],
                              first_MOhm=pair["first"], second_MOhm=pair["second"], delta_MOhm=pair["delta"]))
    return dict(resistance_recordings=recordings, resistance_sweeps=sweeps, resistance_units=units,
                resistance_groups=groups, resistance_comparisons=comparisons, resistance_pairs=pairs)


def save_resistance_intermediates(result, output_root, cancel=lambda: False, log=lambda message: None):
    """Copy whole source datasets into new versioned runs, never overwrite sources."""
    validate_result_sources(result)
    by_path, paths = defaultdict(list), []
    for cached in result["cell_analyses"]:
        by_path[cached["metadata"]["path"]].append(cached)
    for path, cells in by_path.items():
        check_cancel(cancel)
        for cached in cells:
            check_source(cached["metadata"])
        dataset = load_dataset(path)
        for cached in cells:
            check_source(cached["metadata"])
            dataset["cells"][cached["metadata"]["raw_cell_id"]]["intrinsic_properties"]["resistance_analysis"] = deepcopy(cached["analysis"])
            if "membrane_analysis" in cached:
                dataset["cells"][cached["metadata"]["raw_cell_id"]]["intrinsic_properties"]["membrane_analysis"] = deepcopy(cached["membrane_analysis"])
        dataset["metadata"]["resistance_revision_source"] = dict(dataset_path=path, edited_utc=datetime.now(timezone.utc).isoformat())
        log(f"Saving resistance intermediate revision of {path}")
        paths.append(str(save_dataset(dataset, output_root, cancel)))
    return paths


def save_resistance_results(result, output_root, save_figures=True, cancel=lambda: False,
                            log=lambda message: None, *, save_ai=False, figure_layouts=None):
    from .infusion_group import GroupParameters
    from .infusion_group_plots import save_group_results
    validate_result_sources(result)
    wrapper = dict(analysis_category="intrinsic", parameters=asdict(GroupParameters()),
        selection=[], records=[], groups=[], skipped=[], movement_groups=[], movement_bin_groups=[],
        lfp_trial_selection=[], group_exclusions=result["group_exclusions"], resistance=result,
        display_settings=dict(figure_layouts=figure_layouts or {}))
    return save_group_results(wrapper, output_root, save_figures, cancel, log, save_ai=save_ai)

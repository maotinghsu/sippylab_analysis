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
from .infusion_group_traces import check_source
from .infusion_group_membership import GroupExclusions, cell_identity, group_regions
from .infusion_resistance import METRICS, ensure_resistance, parameters_value
from .video_storage import check_cancel

GROUP_FIELDS = ("treatment", "dose_mg_kg", "cell_type", "region", "period")
ASSIGNMENT_FIELDS = ("treatment", "dose_mg_kg", "period", "recording_date")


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
            conditions = {(str(r["treatment"]), str(r["dose_mg_kg"])) for r in refs}
            dates = {str(r.get("recording_date", "")) for r in refs if r.get("recording_date")}
            for name in recordings or ():
                recording = recordings[name]
                date = _date(_read(recording, "clock_at_run_start", [])) or (next(iter(dates)) if len(dates) == 1 else "")
                condition = next(iter(conditions)) if len(conditions) == 1 else ("", "")
                row = dict(source, recording_id=name, recording_date=date,
                    treatment=condition[0], dose_mg_kg=condition[1], period="Characterization",
                    included=all(len(revisions[cell_identity(ref)]) == 1 for ref in refs))
                row.update({k: v for k, v in assigned.get(name, {}).items() if k in ASSIGNMENT_FIELDS})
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
                          for name in ("resistance_analysis", "membrane_resistance")})
    check_cancel(cancel)
    check_source(row)
    return result


def build_resistance_groups(records):
    pools = defaultdict(lambda: defaultdict(list))
    for record in records:
        row = record["metadata"]
        if record["group_exclusion_reason"]:
            continue
        for region in group_regions(row, "vm"):
            key = (row["treatment"], row["dose_mg_kg"], row["cell_type"], region, row["period"])
            pools[key][cell_identity(row)].append(record)
    groups = []
    def order(item):
        key = item[0]
        rank = {"Characterization": 0, "PRE": 1, "POST": 2}.get(key[-1], 3)
        return (*key[:-1], rank, key[-1])
    for key, cells in sorted(pools.items(), key=order):
        units = []
        for unit, repeats in sorted(cells.items()):
            # Require a complete resistance triplet so Rm = Rt - Rs also holds in means.
            valid = [r for r in repeats if all(np.isfinite(r["summary"].get(m, np.nan)) for m in METRICS)]
            if valid:
                units.append(dict(unit=list(unit), mouse_id=unit[0], recording_count=len(valid),
                    **{m: float(np.mean([r["summary"][m] for r in valid])) for m in METRICS}))
        summary = {m: dict(mean=float(np.mean([u[m] for u in units])) if units else np.nan,
            sem=float(np.std([u[m] for u in units], ddof=1)/np.sqrt(len(units))) if len(units) > 1 else np.nan)
            for m in METRICS}
        groups.append(dict(zip(GROUP_FIELDS, key), units=units, summary=summary, n=len(units),
                           mouse_count=len({u["mouse_id"] for u in units})))
    return groups


def analyze_resistance_rows(rows, parameters=None, force=False, group_exclusions=None,
                            log=lambda message: None, cancel=lambda: False):
    parameters = parameters_value(parameters)
    selected = validate_rows(rows)
    exclusions = GroupExclusions.from_value(group_exclusions)
    caches, records = {}, []
    for row in selected:
        check_cancel(cancel)
        key = row["path"], row["raw_cell_id"]
        if key not in caches:
            cell = load_resistance_cell(row, cancel)
            analysis, origin = ensure_resistance(cell, parameters, force)
            caches[key] = dict(metadata=dict(row), analysis=analysis, origin=origin)
            log(f"Resistance {origin}: {row['mouse_id']} / cell {row['raw_cell_id']}")
        cached = caches[key]
        analysis = cached["analysis"]
        analysis["assignments"][row["recording_id"]] = {k: row[k] for k in ASSIGNMENT_FIELDS}
        summary = analysis["per_recording"].get(row["recording_id"])
        if summary is None:
            raise ValueError("Characterization selection changed; reload resistance recordings")
        records.append(dict(metadata=row, summary=deepcopy(summary), origin=cached["origin"],
            group_exclusion_reason=exclusions.reason(row, "vm"),
            sweeps={k: v for k, v in analysis["per_sweep_results"].items() if k in summary["sweep_keys"]}))
        check_source(row)
    return dict(parameters=asdict(parameters), selection=deepcopy(rows), records=records,
        groups=build_resistance_groups(records), comparisons=[], cell_analyses=list(caches.values()),
        group_exclusions=asdict(exclusions), methods=dict(units="MOhm", statistical_unit="mouse/date/raw-cell",
            repeats="Mean within cell/condition/period; equal cell weights", comparison="User-selected contrasts only",
            independent_test="Two-sided Mann-Whitney U", paired_test="Two-sided Wilcoxon signed-rank",
            adjustment="none (unadjusted)", source="characterization recordings; never infusion Vm without current"))


def group_label(group):
    return f"{group['treatment']} {group['dose_mg_kg']} mg/kg | {group['cell_type']} | {group['region']} | {group['period']}"


def compare_resistance_groups(first, second, metric, paired=False):
    if metric not in METRICS:
        raise ValueError("Choose series, total or membrane resistance")
    if all(first[k] == second[k] for k in GROUP_FIELDS):
        raise ValueError("Choose two different resistance groups or periods")
    a = {tuple(u["unit"]): u for u in first["units"] if np.isfinite(u[metric])}
    b = {tuple(u["unit"]): u for u in second["units"] if np.isfinite(u[metric])}
    shared = sorted(a.keys() & b.keys())
    result = dict(first={k: first[k] for k in GROUP_FIELDS}, second={k: second[k] for k in GROUP_FIELDS},
        metric=metric, paired=paired, statistic=np.nan, p_value=np.nan, adjustment="none (unadjusted)",
        test="Two-sided Wilcoxon signed-rank" if paired else "Two-sided Mann-Whitney U",
        shared_cells=[list(u) for u in shared], pairs=[], first_values=[], second_values=[])
    if paired:
        result["pairs"] = [dict(unit=list(u), first=a[u][metric], second=b[u][metric], delta=b[u][metric]-a[u][metric]) for u in shared]
        left, right = [a[u][metric] for u in shared], [b[u][metric] for u in shared]
    else:
        left, right = [u[metric] for u in a.values()], [u[metric] for u in b.values()]
    result.update(first_values=left, second_values=right, n_first=len(left), n_second=len(right),
        mouse_count_first=len({u[0] for u in (shared if paired else a)}),
        mouse_count_second=len({u[0] for u in (shared if paired else b)}))
    for side, values in (("first", left), ("second", right)):
        result[side+"_mean_MOhm"] = float(np.mean(values)) if values else np.nan
        result[side+"_sem_MOhm"] = float(np.std(values, ddof=1)/np.sqrt(len(values))) if len(values) > 1 else np.nan
    delta = np.asarray(right)-np.asarray(left) if paired else np.array([])
    result["difference_second_minus_first_MOhm"] = float(np.mean(right)-np.mean(left)) if left and right else np.nan
    result["delta_sem_MOhm"] = float(np.std(delta, ddof=1)/np.sqrt(len(delta))) if len(delta) > 1 else np.nan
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
        for pair in comparison["pairs"]:
            ax.plot([0, 1], [pair["first"], pair["second"]], "o-", color=".65", linewidth=.7)
        for x, side in enumerate(("first", "second")):
            values = comparison[side+"_values"]
            ax.scatter(np.full(len(values), x), values, s=25, alpha=.75)
            if values:
                sem = np.std(values, ddof=1)/np.sqrt(len(values)) if len(values) > 1 else 0.
                ax.errorbar(x, np.mean(values), yerr=sem, fmt="ks", capsize=5)
        ax.set(xticks=[0, 1], xticklabels=[group_label(comparison[s]).replace(" | ", "\n") for s in ("first", "second")],
               ylabel=comparison["metric"].replace("_MOhm", " resistance (MΩ)"))
        text = f"p={comparison['p_value']:.4g} (unadjusted)" if np.isfinite(comparison["p_value"]) else comparison["test_status"]
        ax.set_title(f"{comparison['test']} | {text}\nN={comparison['n_first']} / {comparison['n_second']} cells; mean ± SEM (SEM requires N ≥ 2)")
        return fig
    data = result["groups" if kind == "group" else "records"][index]
    axes = fig.subplots(1, 3)
    for ax, metric in zip(axes, METRICS):
        if kind == "group":
            values = [u[metric] for u in data["units"]]
            ax.scatter(np.arange(len(values)), values)
            if values:
                ax.axhline(data["summary"][metric]["mean"], color="black", label="Mean")
                if len(values) > 1:
                    mean, sem = data["summary"][metric]["mean"], data["summary"][metric]["sem"]
                    ax.axhspan(mean-sem, mean+sem, color="black", alpha=.1, label="SEM")
            ax.set_xlabel("Cell index")
        else:
            sweeps = list(data["sweeps"].values())
            valid = [s for s in sweeps if s["accepted"]]
            ax.scatter([s["current_level_pA"] for s in valid], [s[metric] for s in valid])
            value = data["summary"][metric]
            if np.isfinite(value):
                ax.axhline(value, color="black", label="Recording summary")
            ax.set_xlabel("Current step (pA)")
        ax.set_ylabel(metric.replace("_MOhm", " resistance (MΩ)"))
    if kind == "group":
        title = f"{group_label(data)}\nN={data['n']} cells; {data['mouse_count']} mice"
    else:
        row = data["metadata"]
        title = f"{row['mouse_id']} / {row['recording_date']} / cell {row['raw_cell_id']} / {row['recording_id']}\n{row['period']} | {data['origin']} | {data['group_exclusion_reason'] or data['summary']['reason']}"
    fig.suptitle(title)
    return fig


def sweep_figure(row, sweep_key, analysis, cancel=lambda: False):
    cell = load_resistance_cell(row, cancel)
    entry = cell["characterization"]["recordings"][row["recording_id"]]
    prefix = row["recording_id"]+"__"
    sweep = entry["sweeps"][sweep_key[len(prefix):]]
    measured = analysis["per_sweep_results"][sweep_key]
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
        ax.set_ylabel(label)
    if "series_voltage_mV" in measured:
        axes[0].plot(measured["series_time_s"], measured["series_voltage_mV"], "mo")
    axes[0].set_title(f"{row['mouse_id']} / cell {row['raw_cell_id']} / {sweep_key}\n"
        + " | ".join(f"{m.split('_')[0]}: {measured[m]:.3f} MΩ" for m in METRICS)
        + "\n" + (measured["exclusion_reason"] or measured.get("warning", "")))
    axes[-1].set_xlabel("Time from sweep start (s); blue: baseline, green: total window, magenta: series sample")
    return fig


def export_resistance_tables(result):
    recordings, sweeps, units, groups, comparisons, pairs = [], [], [], [], [], []
    identity_fields = ("path", "mouse_id", "raw_cell_id", "recording_date", "recording_id", "treatment", "dose_mg_kg", "cell_type", "vm_region", "period")
    for record in result["records"]:
        identity = {k: record["metadata"][k] for k in identity_fields}
        recordings.append(dict(identity, origin=record["origin"], group_exclusion_reason=record["group_exclusion_reason"],
            **{k: record["summary"][k] for k in (*METRICS, "valid_level_count", "expected_level_count", "accepted_sweep_count", "reason")}))
        for key, value in record["sweeps"].items():
            sweeps.append(dict(identity, sweep=key, **{k: value.get(k, np.nan) for k in
                (*METRICS, "accepted", "exclusion_reason", "warning", "current_level_pA", "measured_step_pA", "series_time_s", "baseline_mean_mV", "total_mean_mV")}))
    for i, group in enumerate(result["groups"]):
        identity = dict(group_id=i, **{k: group[k] for k in GROUP_FIELDS})
        for unit in group["units"]:
            units.append(dict(identity, mouse_id=unit["unit"][0], recording_date=unit["unit"][1], raw_cell_id=unit["unit"][2],
                              recording_count=unit["recording_count"], **{k: unit[k] for k in METRICS}))
        for metric in METRICS:
            groups.append(dict(identity, metric=metric, n=group["n"], mouse_count=group["mouse_count"], **group["summary"][metric]))
    for i, comparison in enumerate(result["comparisons"]):
        comparisons.append(dict(comparison_id=i, first=group_label(comparison["first"]), second=group_label(comparison["second"]),
            **{k: v for k, v in comparison.items() if k not in {"first", "second", "pairs", "first_values", "second_values", "shared_cells"}}))
        for pair in comparison["pairs"]:
            pairs.append(dict(comparison_id=i, mouse_id=pair["unit"][0], recording_date=pair["unit"][1], raw_cell_id=pair["unit"][2],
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

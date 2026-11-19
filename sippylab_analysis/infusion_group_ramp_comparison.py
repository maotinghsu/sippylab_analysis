"""Independent-group comparisons of eligible cell-level ramp changes."""
from itertools import combinations

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import mannwhitneyu

from .infusion_figure_interactive import format_sample_size, format_unit_identity, tag_unit_scatter


def compatible_ramp_groups(first, second):
    return (first.get("signal") == second.get("signal") == "ramp"
        and all(first.get(key, default) == second.get(key, default) for key, default in
                (("region", ""), ("cell_type", ""), ("comparison", "post"), ("following_index", 0)))
        and (first["treatment"], first["dose_mg_kg"]) != (second["treatment"], second["dose_mg_kg"]))


def condition_label(group):
    return f"{group['treatment']} {group['dose_mg_kg']} mg/kg"


def _changes(group):
    cells = []
    for unit in group["units"]:
        pair = np.asarray(unit["rheobase_pair"], float)
        if pair.shape == (2,) and np.isfinite(pair).all():
            cells.append(dict(unit=list(unit["unit"]), mouse_id=unit["mouse_id"],
                pre_pA=float(pair[0]), comparison_pA=float(pair[1]), delta_pA=float(pair[1]-pair[0])))
    values = np.asarray([cell["delta_pA"] for cell in cells], float)
    return dict({key: group[key] for key in ("treatment", "dose_mg_kg", "region", "cell_type")},
        cells=cells, n=len(cells), mouse_count=len({cell["mouse_id"] for cell in cells}),
        mean_pA=float(np.mean(values)) if len(values) else np.nan,
        sem_pA=float(np.std(values, ddof=1)/np.sqrt(len(values))) if len(values) > 1 else np.nan)


def compare_ramp_groups(first, second):
    if not compatible_ramp_groups(first, second):
        raise ValueError("Choose different treatments/doses with the same region, cell type and ramp timepoint")
    a, b = _changes(first), _changes(second)
    labels = first.get("period_labels", ["PRE", "POST"])
    result = dict(first=a, second=b, region=first["region"], cell_type=first["cell_type"],
        comparison=first.get("comparison", "post"), following_index=first.get("following_index", 0),
        change_label=f"{labels[1]} − {labels[0]}", test="Two-sided Mann–Whitney U",
        adjustment="none (unadjusted)", unit_type="cell", p_value=np.nan, statistic=np.nan,
        difference_second_minus_first_pA=b["mean_pA"]-a["mean_pA"])
    overlap = {tuple(cell["unit"]) for cell in a["cells"]} & {tuple(cell["unit"]) for cell in b["cells"]}
    result["shared_cells"] = [list(unit) for unit in sorted(overlap)]
    if overlap:
        result["test_status"] = "Groups share cells; independent-group test unavailable"
    elif min(a["n"], b["n"]) < 2:
        result["test_status"] = "Insufficient cells (need at least 2 complete pairs per group)"
    else:
        statistic, p_value = mannwhitneyu([cell["delta_pA"] for cell in a["cells"]],
            [cell["delta_pA"] for cell in b["cells"]], alternative="two-sided", method="auto")
        result.update(statistic=float(statistic), p_value=float(p_value), test_status="ok")
    return result


def build_ramp_comparisons(groups):
    comparisons = []
    for (first_index, first), (second_index, second) in combinations(enumerate(groups), 2):
        if compatible_ramp_groups(first, second):
            comparisons.append(dict(compare_ramp_groups(first, second), index=first_index, second_index=second_index))
    return comparisons


def comparison_title(comparison):
    return (f"{condition_label(comparison['first'])} vs {condition_label(comparison['second'])} | "
            f"{comparison['region']} | {comparison['cell_type']} | {comparison['change_label']}")


def ramp_comparison_figure(comparison):
    fig = Figure(figsize=(8, 6), constrained_layout=True)
    ax = fig.subplots()
    for index, (side, color) in enumerate((("first", "#377eb8"), ("second", "#e07b39"))):
        group = comparison[side]
        values = [cell["delta_pA"] for cell in group["cells"]]
        sample_text = format_sample_size(group["n"], "cell", group["mouse_count"])
        legend_lbl = f"{condition_label(group)} ({sample_text})"
        if values:
            offsets = np.linspace(-.08, .08, len(values)) if len(values) > 1 else [0.]
            sc = ax.scatter(index+np.asarray(offsets), values, c=color, alpha=.7, s=28, label=legend_lbl)
            hover_labels = [
                format_unit_identity(
                    cell,
                    "cell",
                    extra=(
                        f"{condition_label(group)} | PRE: {cell['pre_pA']:.4g} pA, "
                        f"Comp: {cell['comparison_pA']:.4g} pA (Δ = {cell['delta_pA']:+.4g} pA)"
                    ),
                )
                for cell in group["cells"]
            ]
            tag_unit_scatter(sc, hover_labels, individual=True, default_visible=True)
            ax.errorbar(index+.16, group["mean_pA"], yerr=group["sem_pA"] if group["n"] > 1 else None,
                        fmt="ko", capsize=5)
        else:
            ax.plot([], [], "o", color=color, label=legend_lbl)
    ax.axhline(0, color=".6", linewidth=.8, linestyle="--")
    labels = [condition_label(comparison[side])+f"\nN={comparison[side]['n']} cells; {comparison[side]['mouse_count']} mice"
              for side in ("first", "second")]
    ax.set(xticks=[0, 1], xticklabels=labels, xlim=(-.4, 1.4),
           ylabel=f"Change in ramp rheobase (pA)\n{comparison['change_label']}")
    ax.legend(fontsize="small")
    test = (f"Two-sided Mann–Whitney U: p={comparison['p_value']:.4g} (unadjusted)"
            if np.isfinite(comparison["p_value"]) else comparison["test_status"])
    fig.suptitle(comparison_title(comparison)+"\nCell changes and mean ± SEM\n"+test)
    return fig


def export_ramp_comparisons(comparisons):
    summaries, cells = [], []
    for number, comparison in enumerate(comparisons, 1):
        summary = dict(comparison_id=number, **{key: comparison[key] for key in
            ("region", "cell_type", "comparison", "following_index", "change_label", "test", "adjustment",
             "test_status", "statistic", "p_value", "difference_second_minus_first_pA")})
        for side in ("first", "second"):
            group = comparison[side]
            summary.update({side+"_"+key: group[key] for key in
                ("treatment", "dose_mg_kg", "n", "mouse_count", "mean_pA", "sem_pA")})
            for cell in group["cells"]:
                cells.append(dict(comparison_id=number, side=side, treatment=group["treatment"],
                    dose_mg_kg=group["dose_mg_kg"], region=group["region"], cell_type=group["cell_type"],
                    comparison=comparison["comparison"], following_index=comparison["following_index"],
                    mouse_id=cell["mouse_id"], recording_date=cell["unit"][1], raw_cell_id=cell["unit"][2],
                    pre_pA=cell["pre_pA"], comparison_pA=cell["comparison_pA"], delta_pA=cell["delta_pA"]))
        summaries.append(summary)
    return dict(ramp_comparisons=summaries, ramp_comparison_cells=cells)

"""Infusion group figures and versioned exports; plotting never changes analysis."""
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, asdict
import csv
import json

import h5py
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import ScalarFormatter

from .infusion_figure_layout import prepare_figure, save_exact_figure
from .infusion_group_identity import group_unit, trial_fields, contributing_mice, select_lfp_trials
from .infusion_group_membership import GroupExclusions, matches_group, exclusion_audit
from .infusion_group_ramp_exclusions import RampGroupExclusions, ramp_exclusion_audit
from .infusion_group_ramp_comparison import (build_ramp_comparisons, compare_ramp_groups,
    comparison_title, ramp_comparison_figure, export_ramp_comparisons)
from .infusion_dataset import _write_node
from .infusion_group import GroupParameters
from .infusion_group_spectral import binned_heatmap, finite_mean
from .infusion_group_power import export_power_tables
from .infusion_group_traces import load_lfp_preview, load_ap_preview, load_ramp_preview
from .infusion_group_movement import MovementParameters
from .video_storage import atomic_json, reserve_run, check_cancel, safe_component


GROUP_SCHEMA = "infusion_group_v13"


@dataclass(frozen=True)
class HeatmapDisplay:
    full_range: bool = True
    start_s: float = -60.
    end_s: float = 60.
    auto_color: bool = True
    color_min: float = 0.
    color_max: float = 1.
    scale: str = "linear"
    frequency_bin_hz: float = 1.

    @classmethod
    def for_signal(cls, signal):
        return cls()

    def validate(self, signal=None):
        if self.scale != "linear":
            raise ValueError("PSD heatmaps use a linear color scale")
        if not np.isfinite(self.frequency_bin_hz) or self.frequency_bin_hz <= 0:
            raise ValueError("Heatmap frequency bin width must be positive")
        if not self.full_range and (not np.isfinite([self.start_s, self.end_s]).all() or self.start_s >= self.end_s):
            raise ValueError("Heatmap time start must be before end")
        if not self.auto_color:
            if not np.isfinite([self.color_min, self.color_max]).all() or self.color_min >= self.color_max:
                raise ValueError("Heatmap color minimum must be below maximum")
            if self.color_min < 0:
                raise ValueError("PSD color limits must be nonnegative")


def heatmap_settings(result, signal):
    config = asdict(HeatmapDisplay.for_signal(signal))
    config.update(result.get("display_settings", {}).get("heatmaps", {}).get(signal, {}))
    settings = HeatmapDisplay(**config)
    settings.validate(signal)
    return settings


def save_figure_multi(fig, save_dir, save_name_base, *, save_ai=False):
    for extension in (("png", "svg", "ai") if save_ai else ("png", "svg")):
        save_exact_figure(fig, Path(save_dir) / (save_name_base+"."+extension))


def group_title(group):
    return (f"{group['signal'].upper()} | {group['treatment']} {group['dose_mg_kg']} mg/kg | "
            f"{group['region']}" + (f" | {group['cell_type']}" if group["cell_type"] else "")
            + (f" | {group['mouse_count']} mice (first trials)" if group["signal"] == "lfp" else ""))


def figure_choices(result):
    """Stable figure descriptors shared by GUI previews and batch saving."""
    choices = []
    for comparison in result.get("ramp_comparisons", build_ramp_comparisons(result["groups"])):
        choices.append(dict(tab="ramp", kind="ramp_compare", index=comparison["index"],
            second_index=comparison["second_index"], title=comparison_title(comparison)))
    references = {(r["metadata"]["path"], r["metadata"]["raw_cell_id"], r["metadata"]["session_id"]): i
                  for i, r in enumerate(result["records"]) if not r.get("linked_followup")}
    for index, group in enumerate(result["groups"]):
        title = group_title(group)
        if group["signal"] == "ramp":
            labels = group.get("period_labels", ["PRE", "POST"])
            choices.append(dict(tab="ramp", kind="rheobase", index=index,
                                title=title + " | " + " / ".join(labels) + " ramp rheobase"))
            continue
        if group["signal"] == "vm" and group.get("bins"):
            for metric in ("mean", "firing_rate"):
                choices.append(dict(tab="intervals", kind="bins", metric=metric, signal="vm", index=index,
                                    title=title+" | Fixed-interval "+metric.replace("_", " ")))
        if group["signal"] == "vm":
            choices.append(dict(tab="vm", kind="mean", index=index, title=title + " | Pre/post Vm"))
        if group.get("linked_timepoints"):
            for metric, tab in (("mean", "vm"), ("sd", "variability"), ("comparison_power", "power")):
                choices.append(dict(tab=tab, kind="linked_timepoints", metric=metric, index=index,
                    title=title + " | PRE / immediate POST / later follow-up"))
        if group.get("moving"):
            for metric in ("mean", "firing_rate") if group["signal"] == "vm" else ("mean",):
                choices.append(dict(tab="vm", kind="moving", metric=metric, index=index, signal=group["signal"],
                    title=title + f" | {group['moving']['window_s']:g}-s moving Δ" + metric.replace("_", " ")))
        if group.get("power_series"):
            choices.append(dict(tab="power", kind="power_series", metric="power", index=index,
                signal=group["signal"], title=title+" | Unsmoothed recorded-signal power"))
        choices.append(dict(tab="variability", kind="sd", index=index, title=title + " | Pre/post trace SD"))
        power_units = "mV²" if group["signal"] == "vm" else "µV²"
        psd_units = "mV²/Hz" if group["signal"] == "vm" else "µV²/Hz"
        for kind, label in (("power", f"Pre/post {group.get('comparison_power_low_hz', 1):g}–{group.get('comparison_power_high_hz', 4):g} Hz power ({power_units})"), ("psd", f"Pre/post PSD ({psd_units})"), ("heatmap", "Group heatmap")):
            choices.append(dict(tab="power", kind=kind, index=index, title=title + " | " + label))
    for index, record in enumerate(result["records"]):
        meta = record["metadata"]
        movement = record.get("movement")
        if movement:
            for name, info in movement["types"].items():
                if info["review"] != "approved":
                    continue
                label = f"{meta['mouse_id']} / {meta['session_id']} | {name.replace('_', ' ').title()}"
                choices.append(dict(tab="movement_results", kind="movement_individual_rate",
                                    index=index, movement_type=name, signal="rate",
                                    title=label+" | Recording PRE/POST event rate"))
                for signal in ("vm", "lfp"):
                    if any(signal in period["traces"] for period in info["periods"].values()):
                        choices.append(dict(tab="movement_results", kind="movement_individual_trace",
                                            index=index, movement_type=name, signal=signal,
                                            title=label+f" | Recording {signal.upper()} event average"))
        for signal in record["signals"]:
            label = f"{meta['mouse_id']} / {meta['session_id']} | {signal.upper()}"
            if not record.get("linked_followup"):
                low, high = (record["signals"][signal]["spectrum"]["comparison_power_"+side+"_hz"] for side in ("low", "high"))
                choices.append(dict(tab="power", kind="individual_power", metric="comparison_power", index=index,
                    signal=signal, title=label+f" | PRE/POST {low:g}–{high:g} Hz power"))
                choices.append(dict(tab="power", kind="individual_psd", index=index, signal=signal,
                    title=label+" | Averaged PRE/POST PSD"))
            else:
                link = meta.get("baseline_reference", {})
                reference = references.get((meta["path"], meta["raw_cell_id"], link.get("session_id")))
                if reference is not None and signal in result["records"][reference]["signals"]:
                    choices.append(dict(tab="power", kind="individual_linked_timepoints", metric="comparison_power",
                        index=index, reference_index=reference, signal=signal,
                        title=label+" | PRE / immediate POST / later follow-up power"))
            if signal == "vm" and record["signals"][signal].get("bins"):
                for metric in ("mean", "firing_rate"):
                    choices.append(dict(tab="intervals", kind="individual_bins", metric=metric, signal=signal, index=index,
                        title=f"{meta['mouse_id']} / {meta['session_id']} | Fixed-interval {metric.replace('_', ' ')}"))
            choices.append(dict(tab="power", kind="individual", index=index, signal=signal,
                title=f"{meta['mouse_id']} / {meta['session_id']} | {signal.upper()} | Individual heatmap"))
            moving = record["signals"][signal].get("moving")
            if moving is not None:
                for metric in (("mean", "firing_rate") if signal == "vm" else ("mean",)):
                    choices.append(dict(tab="vm", kind="individual_moving", metric=metric, index=index, signal=signal,
                        title=f"{meta['mouse_id']} / {meta['session_id']} | {signal.upper()} | {moving['window_s']:g}-s moving Δ{metric.replace('_', ' ')}"))
            if record["signals"][signal].get("power_series"):
                choices.append(dict(tab="power", kind="individual_power_series", metric="power", index=index,
                    signal=signal, title=f"{meta['mouse_id']} / {meta['session_id']} | {signal.upper()} | Unsmoothed recorded-signal power"))
        available = record.get("available_signals", list(record["signals"]))
        if "vm" in available:
            choices.append(dict(tab="ap_traces", kind="trace", view="ap_removed", index=index, signal="vm",
                title=f"{meta['mouse_id']} / {meta['session_id']} | Raw / AP-removed Vm"))
        if meta.get("raw_cell_id") is not None:
            choices.append(dict(tab="ramp", kind="ramp_trace", index=index, signal="vm",
                period="following" if record.get("ramp", {}).get("ignored_pre") else "pre",
                title=f"{meta['mouse_id']} / {meta['session_id']} | Ramp raw sweeps"))
        if available:
            label = " / ".join("Vm" if s == "vm" else "LFP" for s in ("vm", "lfp") if s in available)
            choices.append(dict(tab="traces", kind="trace", view="signals", index=index,
                signal="vm" if "vm" in available else "lfp",
                title=f"{meta['mouse_id']} / {meta['session_id']} | {label} traces"))
        if "lfp" in available:
            choices.append(dict(tab="traces", kind="trace", view="lfp_filter", index=index, signal="lfp",
                title=f"{meta['mouse_id']} / {meta['session_id']} | LFP before / after filtering"))
    for index, group in enumerate(result.get("movement_groups", [])):
        title = (f"{group['movement_type'].replace('_', ' ').title()} | {group['treatment']} "
                 f"{group['dose_mg_kg']} mg/kg")
        if group["signal"] == "rate":
            choices.append(dict(tab="movement_results", kind="movement_rate", index=index,
                                movement_type=group["movement_type"],
                                title=title+" | PRE/POST event rate"))
        else:
            title += f" | {group['signal'].upper()} {group['region']}"
            if group["cell_type"]:
                title += f" {group['cell_type']}"
            if group["signal"] == "lfp":
                title += f" | {len(group['units'])} trials, {group['mouse_count']} mice"
            choices.append(dict(tab="movement_results", kind="movement_trace", index=index,
                                movement_type=group["movement_type"],
                                title=title+" | Event-aligned mean ± SEM"))
            choices.append(dict(tab="movement_results", kind="movement_heatmap", index=index,
                                movement_type=group["movement_type"],
                                title=title+" | Individual-unit heatmap"))
    for index, group in enumerate(result.get("movement_bin_groups", [])):
        choices.append(dict(tab="movement_rates", kind="movement_bins", index=index, signal="rate", movement_type=group["movement_type"],
                            title=f"{group['movement_type'].title()} | {group['treatment']} {group['dose_mg_kg']} mg/kg | Interval rate"))
    for index, record in enumerate(result["records"]):
        for name, info in record.get("movement", {}).get("types", {}).items():
            if info.get("bins"):
                choices.append(dict(tab="movement_rates", kind="movement_individual_bins", index=index, movement_type=name, signal="rate",
                    title=f"{record['metadata']['mouse_id']} / {record['metadata']['session_id']} | {name.title()} interval rate"))
    category = result.get("analysis_category", "all")
    allowed = {"movement": {"movement_results", "movement_rates"},
               "intrinsic": {"ramp"}, "infusion": {"vm", "power", "variability", "intervals"}}
    if category in allowed:
        choices = [choice for choice in choices if choice["tab"] in allowed[category]]
    for choice in choices:
        if choice_level(choice) == "individual":
            meta = result["records"][choice["index"]]["metadata"]
            choice["title"] = choice["title"].replace(f"{meta['mouse_id']} / {meta['session_id']}", trial_fields(meta)["trial_label"])
    return choices


def choice_level(choice):
    """Preview location; descriptors remain shared with batch figure export."""
    return ("individual" if choice["kind"] in {"individual", "individual_power", "individual_psd", "individual_linked_timepoints", "individual_bins", "individual_moving", "individual_power_series", "trace", "ramp_trace",
                                                  "movement_individual_rate", "movement_individual_trace", "movement_individual_bins"}
            else "group")


def movement_review_figure(data, selected=None):
    selected = selected or "whisker"
    labels = {"whisker": "Whisker displacement (z)", "face": "Face displacement (z)"}
    if selected not in labels:
        raise ValueError(f"Unknown movement type: {selected}")
    fig = Figure(figsize=(12, 5), constrained_layout=True)
    ax = fig.subplots()
    times = data["time_s"]
    values = data["signals"][selected]
    indices = data["onsets"][selected]
    ax.plot(times, values, color="black", linewidth=.8)
    ax.axhline(data["criteria"]["threshold_z"], color="red", linestyle=":", linewidth=.7)
    ax.scatter(times[indices], values[indices], s=20, color="darkorange",
               label=f"Candidate onsets ({len(indices)})", zorder=3)
    for start, stop in data["infusion_intervals_s"]:
        ax.axvspan(start, stop, color="grey", alpha=.15)
    ax.set(xlabel="WaveSurfer seconds", ylabel=labels[selected])
    ax.legend(fontsize="small", loc="upper right")
    fig.suptitle(f"Movement detection QC | {selected.replace('_', ' ').title()} | {len(indices)} candidates")
    return fig


def movement_detail_figure(data, title):
    physiology = data["physiology"]
    panels = []
    for signal in ("vm", "lfp"):
        if signal in physiology["signals"]:
            panel = physiology["signals"][signal]
            offset = data["event_time_s"]-data["first_infusion_s"]
            panels.append((panel["line"]["time_s"]-offset, panel["line"]["values"],
                           f"{'Vm (mV)' if signal == 'vm' else 'LFP (µV)'}"))
    for name, label in (("whisker", "Whisker displacement (z)"),
                        ("face", "Face displacement (z)")):
        panels.append((data["time_s"], data["signals"][name], label))
    fig = Figure(figsize=(11, 9), constrained_layout=True)
    axes = fig.subplots(len(panels), 1, sharex=True, squeeze=False).ravel()
    for ax, (times, values, label) in zip(axes, panels):
        artist, = ax.plot(times, values, color="black", linewidth=.6)
        artist.get_path().should_simplify = False
        ax.axvline(0, color="red", linestyle="--", linewidth=.9)
        ax.set(ylabel=label, xlim=data["bounds_s"])
    axes[-1].set_xlabel("Seconds from movement onset")
    fig.suptitle(title+" | native Vm/LFP samples; saved camera frames")
    return fig


def movement_group_figure(group, kind, title):
    fig = Figure(figsize=(10, 6), constrained_layout=True)
    pre_events, post_events = group.get("included_event_counts", (0, 0))
    followup = group.get("followup")
    count_title = f"{title} | included events PRE={pre_events}, POST={post_events}"
    if followup:
        count_title += f", follow-up={followup['included_events']}"
    if kind == "movement_rate":
        ax = fig.subplots()
        periods = ("pre", "post", "followup") if followup else ("pre", "post")
        for unit in group["units"]:
            values = [unit[p] for p in periods]
            if np.isfinite(values).all():
                ax.plot(range(len(periods)), values, color=".75", marker="o", linewidth=.7)
        stats = group["statistics"]
        if stats["n"] or followup:
            means = list(stats["mean"])
            sems = list(stats["sem"])
            if followup:
                means.append(followup["mean"])
                sems.append(0.)
            ax.errorbar(range(len(periods)), means, yerr=np.nan_to_num(sems), color="black", marker="o", linewidth=2)
        else:
            ax.text(.5, .5, f"No paired mice meet the {group['min_events_per_unit_period']}-event minimum",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set(xticks=range(len(periods)), xticklabels=["PRE", "Immediate POST", "Later follow-up"] if followup else ["PRE", "POST"], ylabel="Events / valid camera second",
               title=f"{count_title} | paired mice n={stats['n']}, p={stats['p_value']:.3g}")
    elif kind == "movement_trace":
        ax = fig.subplots()
        periods = [("pre", "black"), ("post", "red")] + ([("followup", "blue")] if followup else [])
        for period, color in periods:
            mean = followup["mean"] if period == "followup" else group[period+"_mean"]
            sem = followup["sem"] if period == "followup" else group[period+"_sem"]
            n = followup["n"] if period == "followup" else group[period+"_n"]
            mice = followup["mouse_count"] if period == "followup" else group[period+"_mice"]
            ax.plot(group["time_s"], mean, color=color,
                    label=f"{period.upper()} (max {np.max(n)} {group['unit_type']}s, {np.max(mice)} mice)")
            ax.fill_between(group["time_s"], mean-sem, mean+sem, color=color, alpha=.2)
        ax.axvline(0, color="orange", linestyle="--")
        if not pre_events and not post_events:
            ax.text(.5, .5, f"No units meet the {group['min_events_per_unit_period']}-event minimum",
                    ha="center", va="center", transform=ax.transAxes)
        ax.set(xlabel="Seconds from movement onset", ylabel="ΔVm (mV)" if group["signal"] == "vm" else "ΔLFP (µV)", title=count_title)
        ax.legend()
    else:
        periods = ("pre", "post", "followup") if followup else ("pre", "post")
        axes = fig.subplots(len(periods), 1, sharex=True)
        for ax, period in zip(axes, periods):
            matrix = np.asarray([unit[period] for unit in group["units"]], float)
            if np.isfinite(matrix).any():
                ax.imshow(matrix, aspect="auto", interpolation="none", origin="lower",
                          extent=[group["time_s"][0], group["time_s"][-1], 0, len(matrix)], cmap="coolwarm")
            else:
                ax.text(.5, .5, f"No units meet the {group['min_events_per_unit_period']}-event minimum",
                        ha="center", va="center", transform=ax.transAxes)
            ax.axvline(0, color="black", linestyle="--")
            ax.set_ylabel(f"{period.upper()} {group['unit_type']}s")
            if group["signal"] == "lfp":
                ax.set_yticks(np.arange(len(matrix))+.5,
                              [u["trial_label"] for u in group["units"]], fontsize=7)
        axes[-1].set_xlabel("Seconds from movement onset")
        fig.suptitle(count_title)
    return fig


def movement_individual_figure(result, choice):
    record = result["records"][choice["index"]]
    name, signal = choice["movement_type"], choice["signal"]
    periods = record["movement"]["types"][name]["periods"]
    shown_periods = ("followup",) if record.get("linked_followup") else ("pre", "post")
    counts = [periods[p]["count"] if signal == "rate" else
              periods[p]["traces"].get(signal, {}).get("count", 0) for p in shown_periods]
    minimum = result.get("movement_group_parameters", {}).get("min_events_per_unit_period", 5)
    group = next((g for g in result.get("movement_groups", []) if g["signal"] == signal
                  and g["movement_type"] == name
                  and g["treatment"] == record["metadata"]["treatment"]
                  and g["dose_mg_kg"] == record["metadata"]["dose_mg_kg"]
                  and (signal == "rate" or g["region"] == record["metadata"][signal+"_region"])
                  and (signal != "vm" or g["cell_type"] == record["metadata"]["cell_type"])), None)
    unit = None
    if group:
        meta = record["metadata"]
        key = list(group_unit(meta, signal))
        unit = next((u for u in group["units"] if u["unit"] == key), None)
    status = (f"minimum {minimum}" if record.get("linked_followup") else
              f"unit eligible PRE={'yes' if unit and unit['eligible'][0] else 'no'}, "
              f"POST={'yes' if unit and unit['eligible'][1] else 'no'}; minimum {minimum}")
    if signal == "rate" and not record.get("linked_followup"):
        status += f"; paired={'yes' if unit and unit.get('paired_eligible') else 'no'}"
    count_text = ", ".join(f"{p.upper()}={n}" for p, n in zip(shown_periods, counts))
    title = f"{choice['title']} | recording events {count_text} | {status}"
    fig = Figure(figsize=(10, 6), constrained_layout=True)
    ax = fig.subplots()
    if signal == "rate":
        values = [periods[p]["rate_hz"] for p in shown_periods]
        ax.plot(range(len(values)), values, "o-", color="black")
        ax.set(xticks=range(len(values)), xticklabels=[p.upper() for p in shown_periods], ylabel="Events / valid camera second")
    else:
        time = record["movement"]["trace_time_s"]
        shown = 0
        for period, color in (("followup", "blue"),) if record.get("linked_followup") else (("pre", "black"), ("post", "red")):
            trace = periods[period]["traces"].get(signal)
            if trace:
                ax.plot(time, trace["mean"], color=color, label=f"{period.upper()} ({trace['count']} events)")
                shown += 1
        ax.axvline(0, color="orange", linestyle="--")
        ax.set(xlabel="Seconds from movement onset", ylabel="ΔVm (mV)" if signal == "vm" else "ΔLFP (µV)")
        if shown:
            ax.legend()
    ax.set_title(title)
    return fig


def _paired_figure(group, metric):
    ramp_only = metric == "rheobase"
    fig = Figure(figsize=(8, 6) if ramp_only else (10, 6), constrained_layout=True)
    if ramp_only:
        ax, delta_ax = fig.subplots(), None
    else:
        ax, delta_ax = fig.subplots(1, 2)
    pairs = np.asarray([u[metric + "_pair"] for u in group["units"]])
    valid = np.isfinite(pairs).all(axis=1)
    pairs = pairs[valid]
    stats = group[metric + "_statistics"]
    for item, pair in zip([u for u, ok in zip(group["units"], valid) if ok], pairs):
        line, = ax.plot([0, 1], pair, "o-", color="0.65", linewidth=.8, markersize=4)
        line.set_gid(item.get("trial_id"))
    if len(pairs):
        ax.errorbar([0, 1], stats["mean"], yerr=stats["sem"] if len(pairs) > 1 else None,
                    fmt="ko-", capsize=4, label="Mean ± SEM" if len(pairs) > 1 else "Mean (N=1)")
        if delta_ax is not None:
            delta = pairs[:, 1]-pairs[:, 0]
            delta_ax.scatter(np.zeros(len(delta)), delta, c="0.55")
            delta_ax.errorbar([.2], [stats["delta_mean"]], yerr=[stats["delta_sem"]] if len(pairs) > 1 else None,
                              fmt="ko", capsize=4)
        ax.legend()
    unit = "pA" if metric == "rheobase" else "mV" if group["signal"] == "vm" else "µV"
    if metric == "comparison_power":
        unit += "²"
    band_label = f"{group.get('comparison_power_low_hz', 1):g}–{group.get('comparison_power_high_hz', 4):g} Hz power"
    label = dict(mean="Subthreshold Vm", comparison_power=band_label,
                 sd="Within-window SD (ddof=0)", rheobase="Reviewed ramp rheobase")[metric]
    labels = group.get("period_labels", ["PRE", "POST"])
    ax.set(xticks=[0, 1], xticklabels=labels, ylabel=label + f" ({unit})")
    if delta_ax is not None:
        delta_ax.axhline(0, color="0.5", linestyle="--", linewidth=.7)
        delta_ax.set(xticks=[0], xticklabels=[labels[1]+" − "+labels[0]], ylabel=f"Change ({unit})", xlim=(-.4, .6))
    mouse_count = len({u["mouse_id"] for u, accepted in zip(group["units"], valid) if accepted})
    p = f"p={stats['p_value']:.4g}" if np.isfinite(stats["p_value"]) else stats["test_status"]
    inference = "Descriptive; first trial per mouse; SEM across mice" if group["signal"] == "lfp" else f"Wilcoxon: {p}"
    fig.suptitle(f"{group_title(group)}\nPaired N={stats['n']} {group['unit_type']}s; {mouse_count} mice | {inference}")
    return fig


def _heatmap(data, title, signal, intervals=None, display=None):
    display = display or HeatmapDisplay.for_signal(signal)
    display.validate(signal)
    fig = Figure(figsize=(11, 6), constrained_layout=True)
    ax = fig.subplots()
    times, frequency, psd = data["time_s"], data["frequency_hz"], data["psd"]
    valid = np.isfinite(psd) & (psd >= 0)
    visible = np.ones(len(times), dtype=bool) if display.full_range else ((times >= display.start_s) & (times <= display.end_s))
    candidates = psd[valid & visible[np.newaxis, :]]
    units = "mV²/Hz" if signal == "vm" else "µV²/Hz"
    if len(times) and (len(candidates) or not display.auto_color):
        if display.auto_color:
            high = max(float(np.max(np.abs(candidates))), 1e-12)
            low = 0.
        else:
            low, high = display.color_min, display.color_max
        norm = Normalize(vmin=low, vmax=high)
        cmap = "viridis"
        if "frequency_edges_hz" in data:
            time_edges = np.r_[times-data["step_s"]/2, times[-1]+data["step_s"]/2]
            mesh = ax.pcolormesh(time_edges, data["frequency_edges_hz"], np.ma.masked_where(~valid, psd),
                                 shading="flat", cmap=cmap, norm=norm, rasterized=True)
        else:
            mesh = ax.pcolormesh(times, frequency, np.ma.masked_where(~valid, psd), shading="nearest", cmap=cmap, norm=norm, rasterized=True)
        fig.colorbar(mesh, ax=ax, label=f"PSD ({units})")
    else:
        ax.text(.5, .5, "No valid PSD in the displayed time range", ha="center", transform=ax.transAxes)
    ax.axvline(0, color="white", linestyle="--", linewidth=.7)
    edges = data.get("frequency_edges_hz", frequency)
    ax.set(ylabel="Frequency (Hz)", ylim=(edges[0], edges[-1]), title=title,
           xlabel="Seconds from first measured infusion onset")
    if not display.full_range:
        ax.set_xlim(display.start_s, display.end_s)
    return fig


def bin_figure(result, choice):
    metric = choice["metric"]
    individual = choice["kind"] == "individual_bins"
    signal = choice["signal"] if individual else result["groups"][choice["index"]]["signal"]
    delta = result.get("display_settings", {}).get("interval_mode", "absolute") == "delta"
    field = metric+"_delta" if delta else metric
    if individual:
        record = result["records"][choice["index"]]
        signal = choice["signal"]
        data = record["signals"][signal]["bins"]
        mean, sem = data.get(field, np.full(len(data["time_s"]), np.nan)), None
        count = np.isfinite(mean).astype(int)
        fraction = data["infusion_fraction"]
    else:
        group = result["groups"][choice["index"]]
        signal, data = group["signal"], group["bins"]
        summary = data["metrics"][field]
        mean, sem, count = summary["mean"], summary["sem"], summary["contributing_units"]
        fraction = summary["infusion_fraction"]
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    ax = fig.subplots()
    time = data["time_s"]
    if not individual:
        for unit in data["units"]:
            ax.plot(time, unit["metrics"][field]["values"], color=".7", linewidth=.8, alpha=.6)
    label = "Recording" if individual else "Group mean ± SEM (N > 1)" if np.any(count > 1) else "Group mean (N ≤ 1)"
    ax.plot(time, mean, "o-", color="black", markersize=3, label=label)
    if sem is not None:
        ax.fill_between(time, mean-sem, mean+sem, color="black", alpha=.15)
    if individual:
        for start, stop in record["infusion_intervals_s"]:
            ax.axvspan(start, stop, color="grey", alpha=.25)
    else:
        for start, stop, amount in zip(data["start_s"], data["end_s"], fraction):
            if np.isfinite(amount) and amount > 0:
                ax.axvspan(start, stop, color="grey", alpha=.35*amount, linewidth=0)
    units = "mV" if signal == "vm" else "µV"
    label = f"Δ mean {'subthreshold Vm' if signal == 'vm' else 'LFP'} ({units})"
    if metric == "power":
        unit = "mV²" if signal == "vm" else "µV²"
        label = f"Δ {data['power_low_hz']:g}–{data['power_high_hz']:g} Hz power ({unit})"
    elif metric == "firing_rate":
        label = "Δ Vm firing rate (Hz)"
    if not delta:
        label = label.removeprefix("Δ ")
    ax.set(ylabel=label, title=choice["title"])
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    if delta or metric != "mean":
        ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
    ax.legend(fontsize="small")
    ax.set_xlabel("Seconds from first measured infusion onset")
    return fig


def power_series_figure(result, choice):
    individual = choice["kind"] == "individual_power_series"
    if individual:
        record = result["records"][choice["index"]]
        data = record["signals"][choice["signal"]]["power_series"]
        mean, sem = data["power"], None
    else:
        data = result["groups"][choice["index"]]["power_series"]
        mean, sem = data["mean"], data["sem"]
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    ax = fig.subplots()
    if not individual:
        for unit in data["units"]:
            unit_line, = ax.plot(data["time_s"], unit["values"], color=".7", linewidth=.8, alpha=.6)
            unit_line.get_path().should_simplify = False
    line, = ax.plot(data["time_s"], mean, color="black", label="Recording" if individual else "Group mean")
    line.get_path().should_simplify = False
    if sem is not None:
        ax.fill_between(data["time_s"], mean-sem, mean+sem, color="black", alpha=.15)
    if individual:
        for start, stop in record["infusion_intervals_s"]:
            ax.axvspan(start, stop, color="grey", alpha=.2)
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    ax.set(xlabel="Seconds from first measured infusion onset",
           ylabel=f"{data['power_low_hz']:g}–{data['power_high_hz']:g} Hz power ({data['power_units']})",
           title=choice["title"])
    ax.legend(fontsize="small")
    return fig


def individual_power_figure(result, choice):
    record = result["records"][choice["index"]]
    signal = choice["signal"]
    spec = record["signals"][signal]["spectrum"]
    linked = choice["kind"] == "individual_linked_timepoints"
    source = result["records"][choice["reference_index"]]["signals"][signal]["spectrum"] if linked else spec
    labels = ["PRE", "Immediate POST" if linked else "POST"]
    values = [source[period+"_comparison_power"] for period in ("pre", "post")]
    reasons = [source.get(period+"_comparison_reason", "") for period in ("pre", "post")]
    if linked:
        labels.append("Later follow-up")
        values.append(spec["followup_comparison_power"])
        reasons.append(spec.get("followup_comparison_reason", ""))
    fig = Figure(figsize=(8, 5), constrained_layout=True)
    ax = fig.subplots()
    line, = ax.plot(range(len(values)), values, "ko-", label="Recording")
    line.set_gid(record["metadata"].get("trial_id"))
    ax.set(xticks=range(len(values)), xticklabels=labels, title=choice["title"],
        ylabel=f"{source['comparison_power_low_hz']:g}–{source['comparison_power_high_hz']:g} Hz power ({source['power_units']})")
    missing = [label+": "+(reason or "Unavailable") for label, value, reason in zip(labels, values, reasons)
               if not np.isfinite(value)]
    if missing:
        ax.text(.02, .02, "\n".join(missing), transform=ax.transAxes, fontsize="small", va="bottom")
    if linked:
        fig.suptitle(f"Reference: {result['records'][choice['reference_index']]['metadata']['session_id']} | "
                     f"Follow-up starts {record['metadata']['baseline_reference']['elapsed_from_infusion_s']:g} s after infusion onset")
    return fig


def psd_figure(data, signal, title, group=False):
    fig = Figure(figsize=(8, 5), constrained_layout=True)
    ax = fig.subplots()
    for period, color in (("pre", "black"), ("post", "red")):
        values = data[period+"_psd"]
        ax.plot(data["frequency_hz"], values, color=color, label=period.upper()+" mean" if group else period.upper())
        sem = data.get(period+"_psd_sem") if group else None
        if sem is not None and np.isfinite(sem).any():
            ax.fill_between(data["frequency_hz"], values-sem, values+sem, color=color, alpha=.18)
        if not group and not np.isfinite(values).any():
            ax.text(.02, .02 if period == "pre" else .08,
                period.upper()+": "+(data.get(period+"_spectral_reason") or "Unavailable"),
                transform=ax.transAxes, fontsize="small")
    units = "mV²/Hz" if signal == "vm" else "µV²/Hz"
    ax.axhline(0, color=".5", linestyle=":")
    ax.set(xlabel="Frequency (Hz)", ylabel=f"PSD ({units})",
           xlim=(data["frequency_hz"][0], data["frequency_hz"][-1]), title=title)
    ax.legend()
    if group:
        counts = "; ".join(f"{period.upper()} N={int(np.min(data[period+'_psd_n']))}–{int(np.max(data[period+'_psd_n']))}"
                           for period in ("pre", "post"))
        fig.suptitle(f"Mean ± SEM across {'cells' if signal == 'vm' else 'mice (first trials)'}; {counts}; SEM requires N > 1")
    return fig


def moving_series(result, choice):
    """Return one comparable moving curve without altering the saved result."""
    individual = choice["kind"] == "individual_moving"
    if choice["kind"] not in {"moving", "individual_moving"}:
        raise ValueError("Select a moving group or individual curve")
    metric, signal = choice["metric"], choice["signal"]
    if metric == "power":
        raise ValueError("Power is shown without a moving average in Power / heatmaps")
    field = metric+"_delta"
    if individual:
        record = result["records"][choice["index"]]
        data = record["signals"][signal]["moving"]
        mean = data[field]
        sem = None
        count = np.isfinite(mean).astype(int)
        label = trial_fields(record["metadata"])["trial_label"]
    else:
        group = result["groups"][choice["index"]]
        if group["signal"] != signal:
            raise ValueError("Moving choice signal does not match its group")
        data = group["moving"]
        summary = data["metrics"][field]
        mean, sem, count = summary["mean"], summary["sem"], summary["contributing_units"]
        label = group_title(group)
    return dict(individual=individual, signal=signal, metric=metric, data=data,
                time=data["time_s"], mean=mean, sem=sem, count=count, label=label)


def moving_ylabel(series):
    signal, metric, data = series["signal"], series["metric"], series["data"]
    if metric == "firing_rate":
        return "Δ Vm firing rate (Hz)"
    return f"Δ mean {'subthreshold Vm (mV)' if signal == 'vm' else 'LFP (µV)'}"


def moving_figure(result, choice):
    series = moving_series(result, choice)
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    ax = fig.subplots()
    if not series["individual"]:
        for unit in series["data"]["units"]:
            ax.plot(series["time"], unit["metrics"][series["metric"]+"_delta"]["values"],
                    color=".7", linewidth=.8, alpha=.6)
    ax.plot(series["time"], series["mean"], color="black", label="Recording" if series["individual"] else "Group mean")
    if series["sem"] is not None:
        ax.fill_between(series["time"], series["mean"]-series["sem"],
                        series["mean"]+series["sem"], color="black", alpha=.15)
    if series["individual"]:
        record = result["records"][choice["index"]]
        for start, stop in record["infusion_intervals_s"]:
            ax.axvspan(start, stop, color="grey", alpha=.2)
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
    ax.set(xlabel="Seconds from first measured infusion onset",
           ylabel=moving_ylabel(series), title=choice["title"])
    ax.legend(fontsize="small")
    return fig


def moving_compare_figure(result, first, second):
    left, right = moving_series(result, first), moving_series(result, second)
    if (left["signal"], left["metric"]) != (right["signal"], right["metric"]):
        raise ValueError("Comparison curves must have the same signal and metric")
    if first == second:
        raise ValueError("Choose two different moving curves")
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    ax = fig.subplots()
    for series, color in ((left, "#1766a1"), (right, "#c45b20")):
        ax.plot(series["time"], series["mean"], color=color, linewidth=1.6,
                label=series["label"] + (" (group)" if not series["individual"] else " (individual)"))
        if series["sem"] is not None:
            ax.fill_between(series["time"], series["mean"]-series["sem"],
                            series["mean"]+series["sem"], color=color, alpha=.15)
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
    ax.set(xlabel="Seconds from first measured infusion onset", ylabel=moving_ylabel(left),
           title=f"Moving {left['metric'].replace('_', ' ')} comparison")
    ax.legend(fontsize="small")
    return fig


def trace_figure(preview, title, view="signals"):
    fig = Figure(figsize=(11, 6), constrained_layout=True)
    if preview is None:
        ax = fig.subplots()
        ax.axis("off")
        ax.text(.5, .5, "Select a recording and click Load / refresh traces.\n"
                "Native data are read on demand; saved inputs remain unchanged.", ha="center", transform=ax.transAxes)
        return fig
    if view == "ap_removed":
        panels = [preview["signals"]["vm"], preview["cleaned_vm"]]
    elif view == "lfp_filter":
        if "lfp" not in preview["signals"]:
            raise ValueError("No saved LFP signal in this recording")
        panels = [dict(preview["signals"]["lfp"], line=preview["raw"], label="Before LFP filtering (QC gaps retained)"),
                  preview["signals"]["lfp"]]
    else:
        panels = [preview["signals"][s] for s in ("vm", "lfp") if s in preview["signals"]]
    axes = fig.subplots(len(panels), 1, sharex=True, sharey=view in {"lfp_filter", "ap_removed"}, squeeze=False).ravel()
    for ax, panel in zip(axes, panels):
        line = panel["line"]
        artist, = ax.plot(line["time_s"], line["values"], color="black", linewidth=.6)
        artist.get_path().should_simplify = False
        for start, stop in preview["infusion_intervals_s"]:
            ax.axvspan(start, stop, color="grey", alpha=.3)
        for start, stop in panel["gaps_s"]:
            ax.axvspan(start, stop, color="purple", alpha=.2)
        for start, stop in panel["edge_intervals_s"]:
            ax.axvspan(start, stop, color="orange", alpha=.2)
        ax.set(ylabel=f"Voltage ({panel['units']})", title=panel["label"], xlim=preview["bounds_s"])
    axes[-1].set_xlabel(preview.get("time_label", "Seconds from first measured infusion onset"))
    if view == "ap_removed":
        low, high = preview["bounds_s"]
        visible = (preview["peak_time_s"] >= low) & (preview["peak_time_s"] <= high)
        flagged = np.asarray([bool(flag) for flag in preview["ap_removal"]["flags"]])
        axes[0].scatter(preview["peak_time_s"][visible], preview["peak_voltage_mV"][visible],
                        s=12, c=np.where(flagged[visible], "darkorange", "red"), zorder=3)
        for start, stop in preview["removal_windows_s"]:
            if stop >= low and start <= high:
                for ax in axes:
                    ax.axvspan(start, stop, color="steelblue", alpha=.25)
        info = preview["ap_removal"]
        title += f" | {len(info['peak_indices'])} detected APs; {info['flagged_spikes']} flagged"
    handles = [Patch(color="grey", alpha=.3, label="Infusion TTL ON"),
                           Patch(color="purple", alpha=.2, label="QC / nonfinite gap"),
                           Patch(color="orange", alpha=.2, label="Filter edge guard / too short")]
    if view == "ap_removed":
        handles = handles[:2] + [Patch(color="steelblue", alpha=.25, label="AP removal window"),
                                Patch(color="red", label="Detected AP peak"),
                                Patch(color="darkorange", label="Flagged AP boundary")]
    axes[0].legend(handles=handles, fontsize="small", loc="upper right")
    fig.suptitle(title + "\nEvery native sample; no trace downsampling")
    return fig


def method_caption(result, choice):
    p = GroupParameters(**result["parameters"])
    if choice["kind"] == "ramp_compare":
        return ("One change per eligible cell; complete PRE/comparison pairs after ramp and mouse/cell exclusions. "
                "Points: cells; black: mean ± SEM. Independent groups; two-sided Mann–Whitney U (unadjusted).")
    if choice["kind"] == "moving_compare":
        return (f"Centered {p.moving_window_s:g}-s moving windows every {p.moving_step_s:g} s; "
                f"coverage ≥ {p.min_coverage:.0%}; each curve subtracts its recording PRE baseline "
                f"({p.pre_start_s:g}…{p.pre_end_s:g} s from first onset). "
                "Group LFP curves use the first trial per mouse/condition; Vm curves weight cells equally.")
    if choice["kind"] in {"movement_bins", "movement_individual_bins"}:
        return (f"Nonoverlapping {p.movement_interval_s:g}-s intervals; half-open bounds; "
                f"coverage >= {p.min_coverage:.0%}; count / valid camera exposure. "
                "No minimum event count per interval. Pool counts/exposure within mouse, then weight mice equally.")
    if choice["kind"].startswith("movement_"):
        m = MovementParameters(**result.get("movement_parameters", {}))
        minimum = result.get("movement_group_parameters", {}).get("min_events_per_unit_period", 5)
        return (f"Reviewed onsets; threshold {m.threshold_z:g} z, quiet baseline {m.baseline_s:g} s; "
                f"group minimum {minimum} events per unit/period; " +
                ("individual recording preview" if choice_level(choice) == "individual" else
                 "LFP epochs from the first trial per mouse/condition; Vm epochs within cells; event rates within mice"))
    if choice["kind"] == "ramp_trace":
        return "Saved reviewed ramp sweeps; every native sample; thresholds are not recalculated"
    if choice["kind"] == "rheobase":
        from .infusion_group_ramps import minimum_sweeps
        return (f"All accepted finite saved rheobases averaged; minimum {minimum_sweeps(p)} sweeps per side. "
                "Following compares original PRE with later saved POST; later PRE is ignored.")
    if choice["kind"] == "sd":
        return (f"SD windows: PRE {p.sd_pre_start_s:g}…{p.sd_pre_end_s:g} s from first onset; "
                f"POST {p.sd_post_start_s:g}…{p.sd_post_end_s:g} s from final offset; ddof=0")
    if choice["kind"] == "trace":
        if choice.get("view") == "ap_removed":
            return "Raw / applied per-recording AP removal; complete finite segments before cropping; every native sample"
        record = result["records"][choice["index"]]
        available = record.get("available_signals", list(record["signals"]))
        descriptions = []
        if "vm" in available and choice.get("view") != "lfp_filter":
            descriptions.append("Recorded Vm with APs")
        if "lfp" in available:
            descriptions.append(f"LFP: {p.lfp_low_hz:g}–{p.lfp_high_hz:g} Hz, zero phase; {3/p.lfp_low_hz:g} s edge guards"
                                if p.lfp_filter_enabled else "LFP: filter disabled")
        return "; ".join(descriptions) + "; signal-specific gaps retained"
    signal = choice.get("signal") or result["groups"][choice["index"]]["signal"]
    is_power = (choice["tab"] == "power") if "tab" in choice else (
        choice["kind"] in {"power", "psd", "heatmap", "individual", "power_series", "individual_power_series"}
        or choice.get("metric") == "comparison_power")
    if is_power:
        text = "Recorded Vm: APs retained" if signal == "vm" else "Recorded LFP: no bandpass filtering"
        text += "; QC exclusions and nonfinite gaps retained; no temporal smoothing"
    elif choice.get("metric") == "firing_rate":
        text = "Unique AP peaks on recorded Vm; applied per-recording dV/dt detection; AP count / valid seconds"
    else:
        text = "Vm: applied per-recording AP removal" if signal == "vm" else (
            f"LFP: {p.lfp_low_hz:g}–{p.lfp_high_hz:g} Hz Butterworth, zero phase; edges {3/p.lfp_low_hz:g} s excluded"
            if p.lfp_filter_enabled else "LFP: unfiltered")
    if is_power or choice.get("metric") == "power":
        if choice_level(choice) == "individual":
            spec = result["records"][choice["index"]]["signals"][signal]["spectrum"]
            spacings = [spec["native_frequency_spacing_hz"]]
        else:
            spacings = result["groups"][choice["index"]].get("native_frequency_spacings_hz", [1/p.spectral_window_s])
        spacing_label = ", ".join(f"{v:g}" for v in spacings)
        text += f"\nHann {p.spectral_window_s:g} s; step {p.spectral_step_s:g} s ({p.overlap_fraction:.0%} overlap)"
        text += f"\nNative frequency spacing: {spacing_label} Hz"
    if choice["kind"] in {"power_series", "individual_power_series"}:
        text += (f"\nAbsolute {p.bin_power_low_hz:g}–{p.bin_power_high_hz:g} Hz band power from each Hann window; "
                 "no moving average or PRE subtraction")
    if choice["kind"] in {"bins", "individual_bins"}:
        text += f"\n{p.interval_s:g}-second intervals; coverage ≥ {p.min_coverage:.0%}"
        if choice["metric"] == "power":
            text += f"; integrated {p.bin_power_low_hz:g}–{p.bin_power_high_hz:g} Hz power"
        text += (f"\nΔ = interval − recording PRE baseline ({p.pre_start_s:g}…{p.pre_end_s:g} s from first onset)"
                 if result.get("display_settings", {}).get("interval_mode", "absolute") == "delta"
                 else "\nAbsolute values; PRE-subtracted values also exported")
    if choice["kind"] in {"moving", "individual_moving"}:
        text += f"\nCentered {p.moving_window_s:g}-s moving windows every {p.moving_step_s:g} s; coverage ≥ {p.min_coverage:.0%}"
        text += f"\nΔ = moving window − recording PRE baseline ({p.pre_start_s:g}…{p.pre_end_s:g} s from first onset)"
    if choice["kind"] in {"power", "psd", "heatmap", "individual", "individual_power", "individual_psd", "individual_linked_timepoints"}:
        units = "mV²" if signal == "vm" else "µV²"
        text += f"\nAbsolute PSD ({units}/Hz); integrated band power ({units})"
        low, high = getattr(p, signal+"_frequency_low_hz"), getattr(p, signal+"_frequency_high_hz")
        if choice["kind"] in {"power", "individual_power", "individual_linked_timepoints"}:
            low, high = p.comparison_power_low_hz, p.comparison_power_high_hz
        text += f"; frequency band {low:g}–{high:g} Hz"
    if choice["kind"] in {"heatmap", "individual"}:
        width = heatmap_settings(result, signal).frequency_bin_hz
        text += f"\nHeatmap bin width: {width:g} Hz"
        edges = np.r_[np.arange(low, high, width), high]
        if len(edges) > 1 and not np.isclose(edges[-1]-edges[-2], width):
            text += f"; final bin {edges[-2]:g}–{edges[-1]:g} Hz ({edges[-1]-edges[-2]:g} Hz wide)"
    return text


def make_figure(result, choice, trace_data=None):
    fig = _make_figure(result, choice, trace_data)
    fig._preview_title = choice.get("title", "Ramp change comparison" if choice["kind"] == "ramp_compare" else "Moving summaries comparison")
    original = fig._suptitle.get_text() if fig._suptitle else ""
    fig.suptitle((original + "\n" if original else "") + method_caption(result, choice), fontsize=11)
    signal = choice.get("signal", "")
    if not signal and "index" in choice:
        collection = result.get("movement_groups", []) if choice["kind"].startswith("movement_") else result.get("groups", [])
        if choice_level(choice) != "individual" and choice["index"] < len(collection):
            signal = collection[choice["index"]]["signal"]
    family = "|".join(str(x) for x in (choice["kind"], signal, choice.get("metric", ""), choice.get("view", "")))
    if signal == "lfp":
        if choice["kind"] in {"power", "psd", "individual_psd", "power_series", "individual_power_series", "heatmap", "individual"} or choice.get("metric") in {"power", "comparison_power"}:
            for ax in fig.axes:
                colorbar = getattr(ax, "_colorbar", None)
                if choice["kind"] in {"heatmap", "individual"} and colorbar is None:
                    continue
                formatter = ScalarFormatter(useOffset=False, useMathText=False)
                formatter.set_powerlimits((0, 0))
                if colorbar is None:
                    ax.yaxis.set_major_formatter(formatter)
                else:
                    colorbar.formatter = formatter
                    colorbar.update_ticks()
        if choice_level(choice) == "group":
            fig._suptitle.set_text(fig._suptitle.get_text()+"\nFirst selected trial per mouse/treatment/dose; descriptive summary; SEM across mice.")
    return prepare_figure(fig, family, result.get("display_settings", {}).get("figure_layouts", {}))


def _make_figure(result, choice, trace_data=None):
    if choice["kind"] in {"individual_power", "individual_linked_timepoints"}:
        return individual_power_figure(result, choice)
    if choice["kind"] == "individual_psd":
        return psd_figure(result["records"][choice["index"]]["signals"][choice["signal"]]["spectrum"],
                          choice["signal"], choice["title"])
    if choice["kind"] == "linked_timepoints":
        group = result["groups"][choice["index"]]
        info = group["linked_timepoints"][choice["metric"]]
        fig = Figure(figsize=(8, 5), constrained_layout=True)
        ax = fig.subplots()
        for row in info["values"]:
            ax.plot(range(3), row, "o-", color=".7", linewidth=.8)
        ax.errorbar(range(3), info["mean"], yerr=np.where(np.isfinite(info["sem"]), info["sem"], 0),
                    fmt="ko-", capsize=4)
        units = ("mV" if group["signal"] == "vm" else "µV")
        if choice["metric"] == "comparison_power":
            units += "²"
        ax.set(xticks=range(3), xticklabels=["PRE", "Immediate POST", "Later follow-up"],
               ylabel=f"{choice['metric'].replace('_', ' ').title()} ({units})", title=choice["title"])
        fig.suptitle(f"{choice['title']}\nPaired N={info['pre_followup']['n']} {group['unit_type']}s for PRE vs follow-up")
        return fig
    if choice["kind"] == "moving_compare":
        return moving_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "ramp_compare":
        return ramp_comparison_figure(compare_ramp_groups(result["groups"][choice["index"]],
                                                       result["groups"][choice["second_index"]]))
    if choice["kind"] in {"moving", "individual_moving"}:
        return moving_figure(result, choice)
    if choice["kind"] in {"power_series", "individual_power_series"}:
        return power_series_figure(result, choice)
    if choice["kind"] in {"movement_bins", "movement_individual_bins"}:
        return movement_bins_figure(result, choice)
    if choice["kind"] in {"movement_individual_rate", "movement_individual_trace"}:
        return movement_individual_figure(result, choice)
    if choice["kind"].startswith("movement_"):
        return movement_group_figure(result["movement_groups"][choice["index"]], choice["kind"], choice["title"])
    if choice["kind"] == "ramp_trace":
        return ramp_trace_figure(trace_data, choice)
    if choice["kind"] == "trace":
        return trace_figure(trace_data, choice["title"], choice.get("view", "signals"))
    if choice["kind"] in {"bins", "individual_bins"}:
        return bin_figure(result, choice)
    if choice["kind"] == "individual":
        record = result["records"][choice["index"]]
        display = heatmap_settings(result, choice["signal"])
        return _heatmap(binned_heatmap(record["signals"][choice["signal"]]["spectrum"], display.frequency_bin_hz, choice["signal"]),
                        choice["title"], choice["signal"], record["infusion_intervals_s"], display)
    group = result["groups"][choice["index"]]
    if choice["kind"] in {"mean", "power", "sd", "rheobase"}:
        power_metric = "comparison_power"
        return _paired_figure(group, power_metric if choice["kind"] == "power" else choice["kind"])
    if choice["kind"] == "heatmap":
        display = heatmap_settings(result, group["signal"])
        return _heatmap(group_heatmap(result, group, display), choice["title"] + f" | {group['unit_type']}-weighted",
                        group["signal"], display=display)
    return psd_figure(group, group["signal"], choice["title"], group=True)


def group_heatmap(result, group, display):
    units = defaultdict(list)
    signal, times = group["signal"], group["time_s"]
    last = None
    included = {tuple(unit["unit"]) for unit in group["units"]}
    exclusions = GroupExclusions.from_value(result.get("group_exclusions"))
    for record in result["records"]:
        if record.get("linked_followup"):
            continue
        meta = record["metadata"]
        if signal not in record["signals"] or any(meta[k] != group[k] for k in ("treatment", "dose_mg_kg")):
            continue
        if not exclusions.includes(meta, signal) or not matches_group(meta, group):
            continue
        if group_unit(meta, signal) not in included:
            continue
        last = binned_heatmap(record["signals"][signal]["spectrum"], display.frequency_bin_hz, signal)
        values = np.full((len(last["frequency_hz"]), len(times)), np.nan)
        values[:, np.searchsorted(times, last["time_s"])] = last["psd"]
        unit = group_unit(meta, signal)
        units[unit].append(values)
    values = [finite_mean(repeats) for repeats in units.values()]
    return dict(last, time_s=times, psd=finite_mean(values), infusion_fraction=group["infusion_fraction"],
                contributing_units=np.isfinite(values).sum(axis=0),
                contributing_mice=contributing_mice(list(units), np.isfinite(values)))


def ramp_trace_figure(data, choice):
    fig = Figure(figsize=(11, 6), constrained_layout=True)
    period, key = choice.get("period", "pre"), choice.get("sweep")
    sweeps = (data or {}).get("post" if period == "following" else period, {}).get("sweeps", {})
    if key is None and sweeps:
        key = next(iter(sweeps))
    if key not in sweeps:
        ax = fig.subplots()
        ax.axis("off")
        ax.text(.5, .5, f"{period.upper()}: no saved raw ramp sweep" if data is not None else
                "Select a recording and load ramp sweeps.", ha="center", transform=ax.transAxes)
        return fig
    sweep = sweeps[key]
    fs = float(sweep["sampling_rate_hz"])
    axes = fig.subplots(2, 1, sharex=True)
    for ax, field, label in zip(axes, ("vm_mV", "current_pA"), ("Vm (mV)", "Current (pA)")):
        values = np.asarray(sweep[field])
        artist, = ax.plot(np.arange(len(values))/fs, values, color="black", linewidth=.6)
        artist.get_path().should_simplify = False
        if "injection_window_s" in sweep:
            ax.axvspan(*sweep["injection_window_s"], color="orange", alpha=.15)
        threshold = int(sweep.get("threshold_sample", -1))
        if 0 <= threshold < len(values):
            ax.axvline(threshold/fs, color="red", linestyle="--", linewidth=.7)
            ax.plot([threshold/fs], [values[threshold]], "ro", markersize=4)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Seconds from sweep start")
    state = "Accepted" if sweep.get("accepted") else "Rejected"
    axes[0].set_title(f"{period.upper()} / {key} | {state} | rheobase {sweep.get('rheobase_pA', np.nan):g} pA\n"
                      + sweep.get("exclusion_reason", ""))
    return fig


def export_tables(result):
    from .infusion_group_resistance import export_resistance_tables
    recordings, units, statistics, ramps, spectra = [], [], [], [], []
    for record in result["records"]:
        meta = record["metadata"]
        for signal, data in record["signals"].items():
            row = {k: meta[k] for k in ("path", "mouse_id", "recording_date", "raw_cell_id", "session_id", "treatment", "dose_mg_kg", "cell_type", "vm_region", "lfp_region", "trial_id", "trial_label")}
            row["signal"] = signal
            spec = data["spectrum"]
            row["power_normalization"] = "none"
            row.update(psd_units=spec["psd_units"], power_units=spec["power_units"])
            row.update({"power_"+key: spec[key] for key in
                        ("input_signal", "ap_removal_applied", "lfp_filter_applied", "temporal_smoothing") if key in spec})
            if signal == "vm" and "ap_removal" in data:
                row.update({"ap_"+k: v for k, v in data["ap_removal"]["parameters"].items()})
                row["ap_flagged_spikes"] = data["ap_removal"]["flagged_spikes"]
            row.update({k: data["spectrum"][k] for k in ("window_s", "effective_window_s", "step_s", "overlap_fraction", "native_frequency_spacing_hz", "method")})
            row.update({"filter_"+k: v for k, v in data["filter"].items() if not isinstance(v, list)})
            if record.get("linked_followup"):
                row["period"] = "later_followup"
                row["baseline_reference_session_id"] = meta["baseline_reference"]["session_id"]
                row["elapsed_from_infusion_s"] = meta["baseline_reference"]["elapsed_from_infusion_s"]
                row["followup_start_s"] = data["followup"]["start_s"]
                row["followup_end_s"] = data["followup"]["end_s"]
                row["followup_mean"] = data["followup"]["mean"]
                row["followup_sd"] = data["followup"]["sd"]
                row["followup_comparison_power"] = spec["followup_comparison_power"]
                row["followup_reason"] = data["followup"]["reason"]
                recordings.append(row)
                continue
            for period in ("pre", "post"):
                row.update({period+"_"+k: v for k, v in data["windows"][period].items()})
                sd = data.get("sd_windows", data["windows"])[period]
                row[period+"_sd"] = sd["sd"]
                row.update({"sd_"+period+"_"+key: value for key, value in sd.items() if key != "mean"})
                row.update({period+"_"+k: data["spectrum"][period+"_"+k] for k in ("power", "spectral_coverage", "spectral_windows", "spectral_reason")})
                fields = ("comparison_power", "comparison_coverage", "comparison_windows", "comparison_reason")
                row.update({period+"_"+k: spec[period+"_"+k] for k in fields})
            row.update(comparison_power_low_hz=spec["comparison_power_low_hz"], comparison_power_high_hz=spec["comparison_power_high_hz"])
            recordings.append(row)
        if "ramp" in record:
            row = {k: meta[k] for k in ("path", "mouse_id", "recording_date", "raw_cell_id", "session_id", "treatment", "dose_mg_kg", "cell_type", "vm_region")}
            row.update(require_three=record["ramp"]["require_three"], minimum_sweeps=record["ramp"].get("minimum_sweeps", 1),
                comparison=record["ramp"].get("comparison", "post"), ignored_pre=record["ramp"].get("ignored_pre", False),
                following_index=record["ramp"].get("following_index", 0),
                paired_eligible=bool(np.isfinite(record["ramp"]["pair"]).all()), reason=record["ramp"]["reason"])
            row.update(group_paired_eligible=record["ramp"].get("group_paired_eligible", row["paired_eligible"]),
                       group_reason=record["ramp"].get("group_reason", ""))
            for period, data in record["ramp"]["periods"].items():
                label = "following" if period == "post" and record["ramp"].get("ignored_pre") else period
                if period != "pre" or not record["ramp"].get("ignored_pre"):
                    row.update({label+"_"+k: v for k, v in data.items() if k != "sweep_values"})
            for period, status in record["ramp"].get("group_periods", {}).items():
                label = "original_pre" if period == "pre" and record["ramp"].get("ignored_pre") else (
                    "following" if period == "post" and record["ramp"].get("ignored_pre") else period)
                row.update({label+"_group_"+key: status[key] for key in
                            ("included_accepted_count", "excluded", "eligible", "reason")})
            ramps.append(row)
    for group in result["groups"]:
        identity = {k: group[k] for k in ("signal", "treatment", "dose_mg_kg", "region", "cell_type", "unit_type")}
        if group["signal"] != "ramp":
            for period in ("pre", "post"):
                for i, frequency in enumerate(group["frequency_hz"]):
                    spectra.append(dict(identity, period=period, frequency_hz=float(frequency),
                        mean=float(group[period+"_psd"][i]), sem=float(group[period+"_psd_sem"][i]),
                        n=int(group[period+"_psd_n"][i]), mouse_count=int(group[period+"_psd_mice"][i]),
                        units="mV²/Hz" if group["signal"] == "vm" else "µV²/Hz"))
        if group["signal"] == "ramp":
            identity.update(comparison=group.get("comparison", "post"), following_index=group.get("following_index", 0),
                            comparison_label=group.get("period_labels", ["PRE", "POST"])[1])
        if group["signal"] != "ramp":
            p = GroupParameters(**result["parameters"])
            identity.update({key: getattr(p, key) for key in ("sd_pre_start_s", "sd_pre_end_s", "sd_post_start_s", "sd_post_end_s")})
        metrics = ("rheobase",) if group["signal"] == "ramp" else ("mean", "sd", "power") if group["signal"] == "vm" else ("sd", "power")
        if group["signal"] != "ramp":
            metrics += ("comparison_power",)
            identity["power_normalization"] = "none"
            identity["power_units"] = "mV²" if group["signal"] == "vm" else "µV²"
            identity.update(comparison_power_low_hz=group["comparison_power_low_hz"], comparison_power_high_hz=group["comparison_power_high_hz"])
        for unit in group["units"]:
            row = dict(identity, unit=json.dumps(unit["unit"]), mouse_id=unit["mouse_id"], recordings=unit["recordings"],
                       trial_id=unit.get("trial_id", ""), trial_label=unit.get("trial_label", ""))
            for metric in metrics:
                pair = unit[metric+"_pair"]
                row.update({"pre_"+metric: pair[0], "post_"+metric: pair[1], "delta_"+metric: pair[1]-pair[0],
                            "paired_recordings_"+metric: unit["paired_recordings"][metric]})
            units.append(row)
            if group["signal"] == "ramp":
                row.update(accepted_counts=json.dumps(unit.get("accepted_counts", [])),
                           required_count=unit.get("required_count", 1),
                           source_sessions=json.dumps(unit.get("source_sessions", [])),
                           comparison_sessions=json.dumps(unit.get("comparison_sessions", [])))
                row["eligibility_reasons"] = json.dumps(unit.get("eligibility_reasons", []))
                if group.get("comparison") == "following":
                    row["following_rheobase"] = row.pop("post_rheobase")
        for metric in metrics:
            stats = group[metric+"_statistics"]
            mice = {u["mouse_id"] for u in group["units"] if np.isfinite(u[metric+"_pair"]).all()}
            statistics.append(dict(identity, metric=metric, n=stats["n"], mouse_count=len(mice), pre_mean=stats["mean"][0],
                post_mean=stats["mean"][1], pre_sem=stats["sem"][0], post_sem=stats["sem"][1],
                **{k: stats[k] for k in ("delta_mean", "delta_sem", "p_value", "test", "test_status")}))
            if group.get("comparison") == "following":
                for field in ("mean", "sem"):
                    statistics[-1]["following_"+field] = statistics[-1].pop("post_"+field)
        for metric, linked in group.get("linked_timepoints", {}).items():
            for unit, values in zip(linked["units"], linked["values"]):
                source = next(u for u in group["units"] if u["unit"] == unit)
                units.append(dict(identity, unit=json.dumps(unit), metric=metric, mouse_id=unit[0],
                                  trial_id=source.get("trial_id", ""), trial_label=source.get("trial_label", ""),
                                  period="three_timepoints", pre=values[0],
                                  immediate_post=values[1], later_followup=values[2]))
            statistics.append(dict(identity, metric=metric, period="three_timepoints",
                pre_mean=linked["mean"][0], immediate_post_mean=linked["mean"][1],
                later_followup_mean=linked["mean"][2], pre_n=linked["n"][0],
                immediate_post_n=linked["n"][1], later_followup_n=linked["n"][2],
                pre_mouse_count=linked["mouse_count"][0], immediate_post_mouse_count=linked["mouse_count"][1],
                later_followup_mouse_count=linked["mouse_count"][2],
                test=linked["pre_followup"]["test"], test_status=linked["pre_followup"]["test_status"],
                pre_followup_p_value=linked["pre_followup"]["p_value"]))
    skipped = [dict(path=r["metadata"]["path"], session_id=r["metadata"]["session_id"], signal=r.get("signal", ""), reason=r["reason"]) for r in result["skipped"]]
    selection = result.get("lfp_trial_selection")
    if selection is None:
        selection = select_lfp_trials([r["metadata"] for r in result["records"] if not r.get("linked_followup")],
                                     result.get("group_exclusions"))
    return dict(recordings=recordings, ramps=ramps, units=units, statistics=statistics, skipped=skipped,
                psd_groups=spectra, lfp_trial_selection=selection,
                group_exclusions=result.get("group_exclusion_audit", exclusion_audit(
                    result.get("selection", []), result.get("group_exclusions"))),
                ramp_exclusions=result.get("ramp_exclusion_audit", ramp_exclusion_audit(
                    result["records"], result.get("group_exclusions"), result.get("ramp_exclusions"))),
                **export_ramp_comparisons(result.get("ramp_comparisons", build_ramp_comparisons(result["groups"]))),
                **export_moving_tables(result), **export_movement_tables(result), **export_bin_tables(result),
                **export_movement_bin_tables(result), **export_power_tables(result),
                **(export_resistance_tables(result["resistance"]) if "resistance" in result else {}))


def export_movement_tables(result):
    events, reviews, recordings, units, groups = [], [], [], [], []
    for record in result["records"]:
        movement = record.get("movement")
        if not movement:
            continue
        meta = record["metadata"]
        identity = {key: meta.get(key) for key in ("path", "mouse_id", "recording_date", "raw_cell_id",
                 "session_id", "treatment", "dose_mg_kg", "cell_type", "vm_region", "lfp_region", "trial_id", "trial_label")}
        for event in movement["events"]:
            events.append(dict(identity, **{key: value for key, value in event.items()
                            if key not in ("signal_status", "epoch_index")},
                            signal_status=json.dumps(event["signal_status"]),
                            epoch_index=json.dumps(event["epoch_index"])))
        for name, info in movement["types"].items():
            reviews.append(dict(identity, movement_type=name, review=info["review"],
                                candidate_count=info["candidate_count"],
                                signature=movement["approvals"][name]["signature"]))
            for period, item in info["periods"].items():
                recordings.append(dict(identity, movement_type=name, review=info["review"], period=period,
                    **{key: item[key] for key in ("count", "valid_duration_s", "coverage", "rate_hz", "reason")},
                    vm_epochs=item["traces"].get("vm", {}).get("count", 0),
                    lfp_epochs=item["traces"].get("lfp", {}).get("count", 0)))
    for group in result.get("movement_groups", []):
        identity = {key: group[key] for key in ("signal", "movement_type", "treatment", "dose_mg_kg",
                                                  "region", "cell_type", "unit_type")}
        for unit in group["units"]:
            for period in ("pre", "post") + (("followup",) if "followup" in unit else ()):
                if group["signal"] == "rate":
                    index = {"pre": 0, "post": 1}.get(period)
                    units.append(dict(identity, unit=json.dumps(unit["unit"]), mouse_id=unit["mouse_id"],
                                      trial_id=unit.get("trial_id", ""), trial_label=unit.get("trial_label", ""),
                                      period=period, event_count=unit["event_counts"][index] if index is not None else unit["followup_event_count"],
                                      eligible=unit["eligible"][index] if index is not None else np.isfinite(unit["followup"]),
                                      paired_eligible=unit["paired_eligible"],
                                      valid_duration_s=unit["valid_durations_s"][index] if index is not None else np.nan,
                                      min_events_per_unit_period=group["min_events_per_unit_period"], rate_hz=unit[period]))
                else:
                    for time, value in zip(group["time_s"], unit[period]):
                        units.append(dict(identity, unit=json.dumps(unit["unit"]), mouse_id=unit["mouse_id"],
                                      trial_id=unit.get("trial_id", ""), trial_label=unit.get("trial_label", ""),
                                          period=period, time_s=time, mean=value,
                                          event_count=unit["event_counts"][0 if period == "pre" else 1] if period != "followup" else unit["followup_event_count"],
                                          eligible=unit["eligible"][0 if period == "pre" else 1] if period != "followup" else np.isfinite(unit["followup"]).any(),
                                          min_events_per_unit_period=group["min_events_per_unit_period"]))
        if group["signal"] == "rate":
            stats = group["statistics"]
            groups.append(dict(identity, n=stats["n"], pre_mean=stats["mean"][0], post_mean=stats["mean"][1],
                               pre_sem=stats["sem"][0], post_sem=stats["sem"][1],
                               pre_included_events=group["included_event_counts"][0],
                               post_included_events=group["included_event_counts"][1],
                               min_events_per_unit_period=group["min_events_per_unit_period"],
                               delta_mean=stats["delta_mean"], p_value=stats["p_value"],
                               test=stats["test"], test_status=stats["test_status"]))
            if group.get("followup"):
                later = group["followup"]
                groups.append(dict(identity, period="later_followup", n=later["n"],
                    mean=later["mean"], included_events=later["included_events"],
                    min_events_per_unit_period=group["min_events_per_unit_period"],
                    pre_followup_p_value=later["pre_followup"]["p_value"]))
        else:
            for period in ("pre", "post") + (("followup",) if group.get("followup") else ()):
                for i, time in enumerate(group["time_s"]):
                    summary = group["followup"] if period == "followup" else None
                    groups.append(dict(identity, period=period, time_s=time,
                                       mean=summary["mean"][i] if summary else group[period+"_mean"][i],
                                       sem=summary["sem"][i] if summary else group[period+"_sem"][i],
                                       n=summary["n"][i] if summary else group[period+"_n"][i],
                                       mouse_count=summary["mouse_count"][i] if summary else group[period+"_mice"][i],
                                       included_events=summary["included_events"] if summary else group["included_event_counts"][0 if period == "pre" else 1],
                                       min_events_per_unit_period=group["min_events_per_unit_period"]))
    return dict(movement_events=events, movement_reviews=reviews, movement_recordings=recordings,
                movement_units=units, movement_groups=groups)


def export_moving_tables(result):
    """Long-format native-window, biological-unit, and group moving results."""
    recordings, units, groups = [], [], []
    metrics = ("mean", "firing_rate")
    for record in result["records"]:
        meta = record["metadata"]
        identity = {key: meta.get(key) for key in ("path", "mouse_id", "recording_date", "raw_cell_id",
                    "session_id", "treatment", "dose_mg_kg", "cell_type", "vm_region", "lfp_region", "trial_id", "trial_label")}
        for signal, item in record["signals"].items():
            moving = item.get("moving")
            if moving is None:
                continue
            for i, center in enumerate(moving["time_s"]):
                base = dict(identity, signal=signal, center_s=center,
                    start_s=moving["start_s"][i], end_s=moving["end_s"][i],
                    window_s=moving["window_s"], step_s=moving["step_s"],
                    infusion_fraction=moving["infusion_fraction"][i])
                for metric in metrics if signal == "vm" else metrics[:1]:
                    recordings.append(dict(base, metric=metric, value=moving[metric][i],
                        baseline=moving["baseline_"+metric], delta=moving[metric+"_delta"][i],
                        reason=moving[metric+"_reason"][i],
                        delta_reason=moving[metric+"_delta_reason"][i],
                        valid_duration_s=moving["vm_valid_duration_s"][i] if metric == "firing_rate" else moving["valid_duration_s"][i],
                        coverage=moving["firing_rate_coverage"][i] if metric == "firing_rate" else moving["coverage"][i],
                        spike_count=moving["spike_count"][i] if metric == "firing_rate" else ""))
    for group in result["groups"]:
        moving = group.get("moving")
        if not moving:
            continue
        identity = {key: group[key] for key in ("signal", "treatment", "dose_mg_kg", "region", "cell_type", "unit_type")}
        for metric, summary in moving["metrics"].items():
            for i, center in enumerate(moving["time_s"]):
                base = dict(identity, metric=metric, center_s=center, start_s=moving["start_s"][i],
                    end_s=moving["end_s"][i], window_s=moving["window_s"], step_s=moving["step_s"])
                groups.append(dict(base, mean=summary["mean"][i], sem=summary["sem"][i],
                    contributing_units=summary["contributing_units"][i],
                    contributing_mice=summary.get("contributing_mice", summary["contributing_units"])[i],
                    infusion_fraction=summary["infusion_fraction"][i]))
                for unit in moving["units"]:
                    item = unit["metrics"][metric]
                    units.append(dict(base, unit=json.dumps(unit["unit"]), value=item["values"][i],
                        trial_id=unit.get("trial_id", ""), trial_label=unit.get("trial_label", ""),
                        contributing_recordings=item["contributing_recordings"][i],
                        infusion_fraction=item["infusion_fraction"][i]))
    return dict(moving_recordings=recordings, moving_units=units, moving_groups=groups)


def export_bin_tables(result):
    recordings, units, groups = [], [], []
    for record in result["records"]:
        meta = record["metadata"]
        for signal, item in record["signals"].items():
            bins = item.get("bins")
            if bins is None:
                continue
            for i in range(len(bins["time_s"])):
                row = {key: meta[key] for key in ("path", "mouse_id", "recording_date", "raw_cell_id", "session_id",
                                                 "treatment", "dose_mg_kg", "cell_type", "vm_region", "lfp_region", "trial_id", "trial_label")}
                row.update(signal=signal)
                row.update({key: value[i] if isinstance(value, (list, np.ndarray)) else value for key, value in bins.items()})
                recordings.append(row)
    for group in result["groups"]:
        bins = group.get("bins")
        if not bins:
            continue
        identity = {key: group[key] for key in ("signal", "treatment", "dose_mg_kg", "region", "cell_type", "unit_type")}
        for metric, summary in bins["metrics"].items():
            for i, start in enumerate(bins["start_s"]):
                base = dict(identity, metric=metric, start_s=start, end_s=bins["end_s"][i],
                            interval_s=bins["interval_s"],
                            **{k: bins[k] for k in ("power_low_hz", "power_high_hz") if k in bins})
                groups.append(dict(base, **{key: value[i] for key, value in summary.items()}))
                for unit in bins["units"]:
                    units.append(dict(base, unit=" / ".join(str(v) for v in unit["unit"]),
                                      **{key: value[i] for key, value in unit["metrics"][metric].items()}))
    return dict(bins_recordings=recordings, bins_units=units, bins_groups=groups)


def movement_bins_figure(result, choice):
    individual = choice["kind"] == "movement_individual_bins"
    if individual:
        record = result["records"][choice["index"]]
        data = record["movement"]["types"][choice["movement_type"]]["bins"]
        mean, sem = np.asarray(data["rate_hz"]), None
    else:
        data = result["movement_bin_groups"][choice["index"]]
        mean, sem = data["mean"], data["sem"]
    fig = Figure(figsize=(11, 5), constrained_layout=True)
    ax = fig.subplots()
    if not individual:
        for unit in data["units"]:
            ax.plot(data["time_s"], unit["rate_hz"], color=".75", linewidth=.7)
    ax.plot(data["time_s"], mean, "o-", color="black", markersize=3)
    if sem is not None:
        ax.fill_between(data["time_s"], mean-sem, mean+sem, color="black", alpha=.15)
    if individual:
        for start, stop in record["infusion_intervals_s"]:
            ax.axvspan(start, stop, color="grey", alpha=.2)
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    ax.set(xlabel="Seconds from first measured infusion onset", ylabel="Events / valid camera second (Hz)",
           title=choice["title"]+f" | {data['interval_s']:g}-second intervals")
    return fig


def export_movement_bin_tables(result):
    recordings, units, groups = [], [], []
    for record in result["records"]:
        identity = {k: record["metadata"][k] for k in ("path", "mouse_id", "raw_cell_id", "session_id", "recording_date", "treatment", "dose_mg_kg")}
        for name, info in record.get("movement", {}).get("types", {}).items():
            bins = info.get("bins")
            if bins is None:
                continue
            for i in range(len(bins["time_s"])):
                recordings.append(dict(identity, movement_type=name, **{k: v[i] if isinstance(v, (list, np.ndarray)) else v for k, v in bins.items()}))
    for group in result.get("movement_bin_groups", []):
        identity = {k: group[k] for k in ("movement_type", "treatment", "dose_mg_kg", "interval_s", "unit_type")}
        for i, start in enumerate(group["start_s"]):
            base = dict(identity, start_s=start, end_s=group["end_s"][i], time_s=group["time_s"][i])
            groups.append(dict(base, mean=group["mean"][i], sem=group["sem"][i], contributing_mice=group["contributing_mice"][i]))
            for unit in group["units"]:
                units.append(dict(base, mouse_id=unit["mouse_id"], **{k: unit[k][i] for k in ("count", "valid_duration_s", "rate_hz", "contributing_recordings")}))
    return dict(movement_bins_recordings=recordings, movement_bins_units=units, movement_bins_groups=groups)


def save_group_results(result, output_root, save_figures=True, cancel=lambda: False, log=lambda message: None, *, save_ai=False):
    """Publish completion last; cancelled/failed exports never replace old runs."""
    if save_figures and save_ai:
        from .infusion_illustrator import require_illustrator
        require_illustrator()
    if "resistance" in result:
        from .infusion_group_resistance import validate_result_sources
        validate_result_sources(result["resistance"])
    settings = {signal: asdict(heatmap_settings(result, signal)) for signal in ("vm", "lfp")}
    result = dict(result, display_settings=dict(result.get("display_settings", {}), heatmaps=settings))
    result["group_exclusions"] = asdict(GroupExclusions.from_value(result.get("group_exclusions")))
    result["ramp_exclusions"] = asdict(RampGroupExclusions.from_value(result.get("ramp_exclusions")))
    result["ramp_comparisons"] = result.get("ramp_comparisons", build_ramp_comparisons(result["groups"]))
    if "ramp_exclusion_audit" not in result:
        result["ramp_exclusion_audit"] = ramp_exclusion_audit(
            result["records"], result["group_exclusions"], result["ramp_exclusions"])
    if "group_exclusion_audit" not in result:
        result["group_exclusion_audit"] = exclusion_audit(result.get("selection", []), result["group_exclusions"])
    if "lfp_trial_selection" not in result:
        result["lfp_trial_selection"] = select_lfp_trials(
            [record["metadata"] for record in result["records"] if not record.get("linked_followup")],
            result["group_exclusions"])
    result["heatmaps"] = dict(recordings={str(i): {s: binned_heatmap(d["spectrum"], settings[s]["frequency_bin_hz"], s)
        for s,d in r["signals"].items()} for i,r in enumerate(result["records"])},
        groups={str(i): group_heatmap(result, g, HeatmapDisplay(**settings[g["signal"]]))
                for i,g in enumerate(result["groups"]) if g["signal"] != "ramp"})
    category = result.get("analysis_category", "all")
    output = Path(output_root) / "Infusion_Group"
    folder = reserve_run(output if category == "all" else output / category.title())
    check_cancel(cancel)
    atomic_json(folder / "parameters.json", result["parameters"])
    atomic_json(folder / "selection.json", result["selection"])
    atomic_json(folder / "group_exclusions.json", result["group_exclusions"])
    atomic_json(folder / "ramp_exclusions.json", result["ramp_exclusions"])
    atomic_json(folder / "display_settings.json", result["display_settings"])
    with h5py.File(folder / "group_results.h5", "x") as handle:
        handle.attrs["schema_version"] = GROUP_SCHEMA
        for key, value in result.items():
            check_cancel(cancel)
            _write_node(handle, key, value)
    for name, rows in export_tables(result).items():
        if name in {"group_exclusions", "ramp_exclusions"}:
            pass
        elif category == "movement" and not (name.startswith("movement") or name in {"skipped", "lfp_trial_selection"}):
            continue
        elif category == "intrinsic" and not name.startswith("resistance_") and name not in {"ramps", "units", "statistics", "skipped", "ramp_comparisons", "ramp_comparison_cells"}:
            continue
        elif category == "infusion" and (name.startswith("movement") or name.startswith("ramp")):
            continue
        columns = list(dict.fromkeys(key for row in rows for key in row)) if rows else ["status"]
        with (folder / (name + ".csv")).open("x", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    if save_figures:
        for index, choice in enumerate(figure_choices(result)):
            check_cancel(cancel)
            log(f"Saving figure {index+1}: {choice['title']}")
            trace_data = None
            if choice["kind"] == "trace":
                loader = load_ap_preview if choice.get("view") == "ap_removed" else load_lfp_preview
                trace_data = loader(result["records"][choice["index"]]["metadata"], GroupParameters(**result["parameters"]), cancel=cancel)
            elif choice["kind"] == "ramp_trace":
                trace_data = load_ramp_preview(result["records"][choice["index"]]["metadata"], cancel)
            fig = make_figure(result, choice, trace_data)
            if choice["kind"].startswith("movement_individual_"):
                record = result["records"][choice["index"]]
                signal = choice["signal"]
                region = record["metadata"].get(signal+"_region", "") if signal != "rate" else "behavior"
                figure_folder = (folder / "Movement" / safe_component(choice["movement_type"], "Movement type") /
                                 "Individual" / safe_component(region or "behavior", "Brain region"))
            elif choice["kind"].startswith("movement_"):
                group = result["movement_bin_groups" if choice["kind"] == "movement_bins" else "movement_groups"][choice["index"]]
                signal, region = group.get("signal", "rate"), group.get("region") or "behavior"
                figure_folder = (folder / "Movement" / safe_component(group["movement_type"], "Movement type") /
                                 "Group" / safe_component(region, "Brain region"))
            elif choice_level(choice) == "individual":
                signal = choice["signal"]
                region = result["records"][choice["index"]]["metadata"][signal+"_region"]
                figure_folder = folder / ("LFP" if signal == "lfp" else "Whole_cell") / safe_component(region, "Brain region")
            else:
                group = result["groups"][choice["index"]]
                signal, region = group["signal"], group["region"]
                figure_folder = folder / ("LFP" if signal == "lfp" else "Whole_cell") / safe_component(region, "Brain region")
            figure_folder.mkdir(parents=True, exist_ok=True)
            try:
                save_figure_multi(fig, str(figure_folder), f"Fig{index+1:03d}_{choice['kind']}", save_ai=save_ai)
            finally:
                fig.clear()
            if choice["kind"] == "ramp_trace":
                for period, ramp in trace_data.items():
                    following = result["records"][choice["index"]].get("ramp", {}).get("ignored_pre")
                    if following and period == "pre":
                        continue
                    period = "following" if following else period
                    for sweep_index, sweep in enumerate(ramp.get("sweeps", {})):
                        check_cancel(cancel)
                        fig = make_figure(result, dict(choice, period=period, sweep=sweep), trace_data)
                        try:
                            save_figure_multi(fig, str(figure_folder), f"Fig{index+1:03d}_ramp_{period}_{sweep_index+1:03d}", save_ai=save_ai)
                        finally:
                            fig.clear()
    if "resistance" in result:
        from .infusion_group_resistance import resistance_figure, validate_result_sources
        resistance = result["resistance"]
        atomic_json(folder / "resistance_parameters.json", resistance["parameters"])
        atomic_json(folder / "resistance_selection.json", resistance["selection"])
        if save_figures:
            figure_folder = folder / "Resistance"
            figure_folder.mkdir()
            for kind, entries in (("group", resistance["groups"]), ("individual", resistance["records"]),
                                  ("comparison", resistance["comparisons"])):
                for index in range(len(entries)):
                    check_cancel(cancel)
                    fig = prepare_figure(resistance_figure(resistance, kind, index), "resistance_"+kind,
                        result.get("display_settings", {}).get("figure_layouts", {}))
                    try:
                        save_figure_multi(fig, str(figure_folder), f"{kind}_{index+1:03d}", save_ai=save_ai)
                    finally:
                        fig.clear()
        validate_result_sources(resistance)
    check_cancel(cancel)
    atomic_json(folder / "complete.json", dict(schema=GROUP_SCHEMA, dataset="group_results.h5"))
    return folder

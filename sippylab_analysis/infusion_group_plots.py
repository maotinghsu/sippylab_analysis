"""Infusion group figures and versioned exports; plotting never changes analysis."""
from pathlib import Path
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
import csv
import json
import re

import h5py
import numpy as np
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Patch
from matplotlib.ticker import FixedFormatter, FixedLocator, ScalarFormatter
from scipy.stats import mannwhitneyu, wilcoxon

from .infusion_figure_interactive import (format_sample_size, format_unit_identity,
    series_sample_counts, tag_unit_bars, tag_unit_heatmap, tag_unit_line, tag_unit_scatter)
from .infusion_figure_layout import prepare_figure, save_exact_figure
from .infusion_group_identity import group_unit, trial_fields, contributing_mice, select_lfp_trials
from .infusion_group_membership import (GroupExclusions, matches_group, exclusion_audit,
                                        has_valid_group_metadata, is_none_group_value)
from .infusion_group_ramp_exclusions import RampGroupExclusions, ramp_exclusion_audit
from .infusion_group_ramp_comparison import (build_ramp_comparisons, compare_ramp_groups,
    comparison_title, ramp_comparison_figure, export_ramp_comparisons)
from .infusion_dataset import _write_node
from .infusion_group import GroupParameters
from .infusion_group_spectral import binned_heatmap, finite_mean
from .infusion_group_power import export_power_tables
from .infusion_group_traces import load_lfp_preview, load_ap_preview, load_ramp_preview
from .infusion_group_movement import (MOVEMENT_PERIODS, MOVEMENT_PERIOD_LABELS,
    MovementParameters, MovementGroupParameters, movement_period_labels,
    movement_periods, group_movement_periods)
from .video_storage import atomic_json, reserve_run, check_cancel, safe_component


GROUP_SCHEMA = "infusion_group_v14"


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


def _group_for_choice(result, choice):
    kind = choice.get("kind", "")
    index = choice.get("index")
    if index is None:
        return None
    if kind == "movement_bins":
        groups = result.get("movement_bin_groups", ())
        return groups[index] if 0 <= index < len(groups) else None
    if kind.startswith("movement_"):
        groups = result.get("movement_groups", ())
        return groups[index] if 0 <= index < len(groups) else None
    groups = result.get("groups", ())
    return groups[index] if 0 <= index < len(groups) else None


def _recording_type_label(signal):
    if signal in {"vm", "ramp"}:
        return "Vm"
    if signal == "lfp":
        return "LFP"
    if signal == "rate":
        return "Behavior"
    return str(signal or "Vm").upper()


def _analysis_label_for_choice(result, choice, group=None):
    kind = choice.get("kind", "")
    if kind == "bins":
        return "Fixed-interval " + choice.get("metric", "mean").replace("_", " ")
    if kind == "recording_intervals":
        if choice.get("index") is None:
            return "All groups summary (Mean ± SEM)"
        sub = choice.get("subgroup")
        if sub in {"first_drug", "subsequent_drug"}:
            return f"Post-infusion recording intervals — {INFUSION_SUBGROUP_LABELS[sub]}"
        return "Post-infusion recording intervals (Mean ± SEM)"
    if kind == "mean":
        return "Pre/post Vm"
    if kind == "moving":
        width = group["moving"]["window_s"] if group and group.get("moving") else result.get("parameters", {}).get("moving_window_s", 10)
        return f"{width:g}-s moving Δ{choice.get('metric', 'mean').replace('_', ' ')}"
    if kind == "linked_timepoints":
        metric = choice.get("metric", "mean")
        suffix = "Vm" if metric == "mean" else "SD" if metric == "sd" else "power"
        return f"PRE / POST / follow-up ({suffix})"
    if kind == "power_series":
        return "Unsmoothed recorded-signal power"
    if kind == "sd":
        return "Pre/post trace SD"
    if kind == "power":
        low = group.get("comparison_power_low_hz", 1) if group else 1
        high = group.get("comparison_power_high_hz", 4) if group else 4
        return f"Pre/post {low:g}–{high:g} Hz power"
    if kind == "psd":
        return "Pre/post PSD"
    if kind == "heatmap":
        return "Group heatmap"
    if kind == "rheobase":
        labels = group.get("period_labels", ["PRE", "POST"]) if group else ["PRE", "POST"]
        return " / ".join(labels) + " ramp rheobase"
    if kind == "movement_rate":
        return f"{choice.get('movement_type', '').replace('_', ' ').title()} | PRE/Early/Late event rate"
    if kind == "movement_trace":
        return f"{choice.get('movement_type', '').replace('_', ' ').title()} | Event-aligned mean ± SEM"
    if kind == "movement_heatmap":
        return f"{choice.get('movement_type', '').replace('_', ' ').title()} | Individual-unit heatmap"
    if kind == "movement_bins":
        return f"{choice.get('movement_type', '').replace('_', ' ').title()} | Interval rate"
    return str(choice.get("title", kind))


def annotate_choice_hierarchy(result, choice):
    """Attach cascading categorization metadata to a choice dictionary."""
    if choice_level(choice) != "group":
        return choice
    group = _group_for_choice(result, choice)
    signal = choice.get("signal") or (group.get("signal") if group else "")
    if not signal and choice.get("kind") == "recording_intervals":
        signal = "vm"
    rec_type = _recording_type_label(signal)
    if group is not None:
        region = str(group.get("region") or "").strip() or ("All" if signal == "rate" else "—")
        cell_type = (str(group.get("cell_type") or "").strip() or "—") if rec_type == "Vm" else "—"
        treatment = str(group.get("treatment") or "").strip()
        dose = f"{group.get('dose_mg_kg', '')} mg/kg"
    else:
        region = "All"
        cell_type = "All" if rec_type == "Vm" else "—"
        treatment = "All"
        dose = "All"
    analysis_label = _analysis_label_for_choice(result, choice, group)
    analysis_key = (
        choice.get("kind", ""),
        choice.get("metric", ""),
        choice.get("movement_type", ""),
        group.get("comparison", "") if group else "",
        int(group.get("following_index", 0)) if group else 0,
        choice.get("subgroup") or "",
        choice.get("length_mode") or "",
    )
    choice.update(
        signal=signal,
        recording_type=rec_type,
        region=region,
        cell_type=cell_type,
        treatment=treatment,
        dose_mg_kg=dose,
        analysis_label=analysis_label,
        analysis_key=analysis_key,
    )
    return choice


def figure_choices(result):
    """Stable figure descriptors shared by GUI previews and batch saving."""
    choices = []
    for comparison in result.get("ramp_comparisons", build_ramp_comparisons(result["groups"])):
        choices.append(dict(tab="ramp", kind="ramp_compare", index=comparison["index"],
            second_index=comparison["second_index"], title=comparison_title(comparison)))
    references = {(r["metadata"]["path"], r["metadata"]["raw_cell_id"], r["metadata"]["session_id"]): i
                  for i, r in enumerate(result["records"]) if not r.get("linked_followup")}
    has_vm_intervals = any("post_infusion_interval" in r.get("signals", {}).get("vm", {}) for r in result["records"])
    if has_vm_intervals:
        choices.append(dict(tab="recording_intervals", kind="recording_intervals", index=None, signal="vm",
                            subgroup=None,
                            title="All whole-cell recordings | Post-infusion recording intervals"))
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
        if group["signal"] == "vm" and has_vm_intervals:
            if _is_saline_treatment(group.get("treatment")):
                choices.append(dict(tab="recording_intervals", kind="recording_intervals", index=index, signal="vm",
                                    subgroup="saline",
                                    title=title + " | Post-infusion recording intervals"))
            else:
                subgroups = [
                    ig.get("infusion_subgroup")
                    for ig in build_recording_interval_groups(result, group_index=index)
                    if ig.get("infusion_subgroup") in {"first_drug", "subsequent_drug"}
                ]
                if len(subgroups) == 1:
                    sub = subgroups[0]
                    choices.append(dict(tab="recording_intervals", kind="recording_intervals", index=index, signal="vm",
                                        subgroup=sub,
                                        title=f"{title} | Post-infusion recording intervals | {INFUSION_SUBGROUP_LABELS[sub]}"))
                elif len(subgroups) > 1:
                    choices.append(dict(tab="recording_intervals", kind="recording_intervals", index=index, signal="vm",
                                        subgroup=None,
                                        title=title + " | Post-infusion recording intervals"))
                    for sub in subgroups:
                        choices.append(dict(tab="recording_intervals", kind="recording_intervals", index=index, signal="vm",
                                            subgroup=sub,
                                            title=f"{title} | Post-infusion recording intervals | {INFUSION_SUBGROUP_LABELS[sub]}"))
                else:
                    choices.append(dict(tab="recording_intervals", kind="recording_intervals", index=index, signal="vm",
                                        subgroup=None,
                                        title=title + " | Post-infusion recording intervals"))
        if group["signal"] == "vm":
            choices.append(dict(tab="vm", kind="mean", index=index, title=title + " | Pre/post Vm"))
        if group.get("linked_timepoints"):
            for metric, tab in (("mean", "vm"), ("sd", "variability"), ("comparison_power", "power")):
                choices.append(dict(tab=tab, kind="linked_timepoints", metric=metric, index=index,
                    title=title + " | PRE / immediate POST / later follow-up"))
        if group.get("moving"):
            for metric in ("mean",):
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
            rate_stage_label = ("PRE/POST"
                                if movement_periods(result.get("movement_group_parameters") or movement.get("period_parameters")) == ("pre", "post")
                                else "PRE/Early/Late")
            for name, info in movement["types"].items():
                if info["review"] != "approved":
                    continue
                label = f"{meta['mouse_id']} / {meta['session_id']} | {name.replace('_', ' ').title()}"
                choices.append(dict(tab="movement_results", kind="movement_individual_rate",
                                    index=index, movement_type=name, signal="rate",
                                    title=label+f" | Recording {rate_stage_label} event rate"))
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
                for metric in ("mean",):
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
            stage_label = "PRE/POST" if group_movement_periods(group) == ("pre", "post") else "PRE/Early/Late"
            choices.append(dict(tab="movement_results", kind="movement_rate", index=index,
                                movement_type=group["movement_type"],
                                title=title+f" | {stage_label} event rate"))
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
               "intrinsic": {"ramp"}, "infusion": {"vm", "power", "variability", "intervals", "recording_intervals"}}
    if category in allowed:
        choices = [choice for choice in choices if choice["tab"] in allowed[category]]
    for choice in choices:
        if choice_level(choice) == "individual":
            meta = result["records"][choice["index"]]["metadata"]
            choice["title"] = choice["title"].replace(f"{meta['mouse_id']} / {meta['session_id']}", trial_fields(meta)["trial_label"])
        else:
            annotate_choice_hierarchy(result, choice)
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


def _movement_period_counts(group):
    periods = group_movement_periods(group)
    counts = list(group.get("included_event_counts", ()))
    if len(counts) == len(periods):
        return {p: int(c) for p, c in zip(periods, counts)}
    if len(counts) >= 3:
        return {"pre": int(counts[0]), "early": int(counts[1]), "late": int(counts[2])}
    if len(counts) == 2:
        return {"pre": 0, "early": int(counts[0]), "late": int(counts[1])}
    return {p: 0 for p in periods}


def _unit_period_index(unit, period, length, periods=None):
    if periods is not None:
        return {p: idx for idx, p in enumerate(periods)}.get(period)
    if "post" in unit and "early" not in unit:
        return {"pre": 0, "post": 1}.get(period)
    if length >= 3:
        return {"pre": 0, "early": 1, "late": 2}.get(period)
    return {"early": 0, "late": 1}.get(period)


def _unit_event_count(unit, period, periods=None):
    if period == "followup":
        return int(unit.get("followup_event_count", 0))
    counts = list(unit.get("event_counts", ()))
    idx = _unit_period_index(unit, period, len(counts), periods)
    return int(counts[idx]) if idx is not None and idx < len(counts) else 0


def _unit_eligible(unit, period, periods=None):
    if not unit:
        return False
    if period == "followup":
        val = unit.get("followup")
        return bool(np.isfinite(val).any()) if val is not None else False
    elig = list(unit.get("eligible", ()))
    idx = _unit_period_index(unit, period, len(elig), periods)
    return bool(elig[idx]) if idx is not None and idx < len(elig) else False


def _unit_valid_duration(unit, period, periods=None):
    if period == "followup":
        return np.nan
    durs = list(unit.get("valid_durations_s", ()))
    idx = _unit_period_index(unit, period, len(durs), periods)
    return float(durs[idx]) if idx is not None and idx < len(durs) else np.nan


def _set_mean_sem_ylim(axes, value_arrays, nonneg=False):
    """Scale y-axis tightly to visible Mean ± SEM bounds instead of hidden individual traces."""
    chunks = []
    for arr in value_arrays:
        flat = np.asarray(arr, float).ravel()
        finite = flat[np.isfinite(flat)]
        if finite.size:
            chunks.append(finite)
    if not chunks:
        return
    vals = np.concatenate(chunks)
    lo, hi = float(np.min(vals)), float(np.max(vals))
    span = hi - lo
    pad = 0.05 * span if span > 0 else max(0.1 * abs(lo), 0.1)
    y0 = max(0.0, lo - pad) if nonneg and lo >= 0 else lo - pad
    y1 = hi + pad
    for ax in axes:
        ax.set_ylim(y0, y1)


def movement_group_figure(group, kind, title, period_labels=None, time_range=None):
    labels = period_labels or group.get("period_labels") or movement_period_labels(group.get("period_parameters"))
    base_periods = group_movement_periods(group)
    counts = _movement_period_counts(group)
    followup = group.get("followup")
    count_parts = [f"{labels[p]}={counts.get(p, 0)}" for p in base_periods]
    if followup:
        count_parts.append(f"{labels['followup']}={followup['included_events']}")
    count_title = f"{title} | included events {', '.join(count_parts)}"
    if kind == "movement_rate":
        fig = Figure(figsize=(10, 6), constrained_layout=True)
        ax = fig.subplots()
        periods = (*base_periods, "followup") if followup else base_periods
        period_labels_list = [labels[p] for p in periods]
        for unit in group["units"]:
            values = [float(unit.get(p, np.nan)) for p in periods]
            if np.isfinite(values).any():
                line, = ax.plot(range(len(periods)), values, color=".75", marker="o", linewidth=.7)
                parts = [f"{lbl}: {val:.4g} Hz" for lbl, val in zip(period_labels_list, values) if np.isfinite(val)]
                if unit.get("raw_cell_id"):
                    parts.insert(0, f"Cells: {unit['raw_cell_id']}")
                tag_unit_line(line, format_unit_identity(unit, "mouse", extra=" | ".join(parts)),
                              individual=True, default_visible=True)
        if base_periods == ("pre", "post"):
            stats = group.get("period_statistics", {}).get("pre_post", group["statistics"])
        else:
            stats = group.get("period_statistics", {}).get("early_late", group["statistics"])
        n_any = len({u["mouse_id"] for u in group["units"] if any(np.isfinite(u.get(p, np.nan)) for p in periods)})
        sample_text = format_sample_size(stats["n"] if stats["n"] else n_any, "mouse")
        if followup:
            sample_text += f"; follow-up n = {int(followup['n'])}"
        means = [float(group.get(f"{p}_mean", np.nan)) for p in base_periods]
        sems = [float(group.get(f"{p}_sem", np.nan)) for p in base_periods]
        if followup:
            means.append(float(followup["mean"]))
            f_sem = float(followup.get("sem", np.nan))
            sems.append(f_sem if np.isfinite(f_sem) else 0.0)
        if np.isfinite(means).any():
            ax.errorbar(range(len(periods)), means, yerr=np.nan_to_num(sems), color="black",
                        marker="o", linewidth=2, capsize=4, label=f"Mouse mean ± SEM ({sample_text})", zorder=4)
        else:
            ax.plot([], [], "ko-", linewidth=2, label=f"Mouse mean ± SEM ({sample_text})")
            ax.text(.5, .5, f"No paired mice meet the {group['min_events_per_unit_period']}-event minimum",
                    ha="center", va="center", transform=ax.transAxes)
        p_main = f"p={stats['p_value']:.3g}" if np.isfinite(stats["p_value"]) else stats.get("test_status", "Unavailable")
        if base_periods == ("pre", "post"):
            stat_note = f"PRE vs POST {p_main}"
        else:
            p_pe = group.get("period_statistics", {}).get("pre_early", {})
            pe_note = f", PRE vs Early p={p_pe['p_value']:.3g}" if np.isfinite(p_pe.get("p_value", np.nan)) else ""
            stat_note = f"Early vs Late {p_main}{pe_note}"
        ax.set(xticks=range(len(periods)), xticklabels=period_labels_list, ylabel="Events / valid camera second",
               title=f"{count_title} | paired mice n={stats['n']}, {stat_note}")
        ax.legend(fontsize="small")
    elif kind == "movement_trace":
        color_map = {"pre": "#4d4d4d", "post": "#1766a1", "early": "#1766a1", "late": "#c45b20", "followup": "#2a9d8f"}
        stage_specs = [(p, color_map[p]) for p in base_periods]
        if followup:
            stage_specs.append(("followup", color_map["followup"]))
        fig = Figure(figsize=(max(9.0, 4.0 * len(stage_specs)), 5.8), constrained_layout=True)
        axes = fig.subplots(1, len(stage_specs), sharex=True, sharey=True, squeeze=False).ravel()
        for ax, (period, color) in zip(axes, stage_specs):
            p_label = labels[period]
            for unit in group["units"]:
                u_trace = np.asarray(unit.get(period, []), dtype=float)
                if u_trace.size and np.isfinite(u_trace).any():
                    ev_count = _unit_event_count(unit, period, base_periods)
                    u_line, = ax.plot(group["time_s"], u_trace, color=color, linewidth=.85, alpha=.45, zorder=1.5)
                    tag_unit_line(u_line, format_unit_identity(unit, group["unit_type"],
                                  extra=f"Period: {p_label} | Events: {ev_count}"),
                                  individual=True, default_visible=True)
            mean = (followup["mean"] if period == "followup"
                    else group.get(period+"_mean", np.full_like(group["time_s"], np.nan)))
            sem = (followup["sem"] if period == "followup"
                   else group.get(period+"_sem", np.full_like(group["time_s"], np.nan)))
            n = np.asarray(followup["n"] if period == "followup" else group.get(period+"_n", 0), int)
            mice = np.asarray(followup["mouse_count"] if period == "followup" else group.get(period+"_mice", 0), int)
            n_u = int(np.max(n)) if np.ndim(n) and len(n) else (int(n) if np.ndim(n) == 0 else 0)
            n_m = int(np.max(mice)) if np.ndim(mice) and len(mice) else (int(mice) if np.ndim(mice) == 0 else 0)
            sample_text = format_sample_size(n_u, group["unit_type"], n_m)
            ax.plot(group["time_s"], mean, color=color, linewidth=2.0, zorder=3,
                    label=f"{p_label} mean ± SEM ({sample_text})")
            ax.fill_between(group["time_s"], mean-sem, mean+sem, color=color, alpha=.2, zorder=2)
            ax.axvline(0, color="orange", linestyle="--")
            ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
            stage_events = followup["included_events"] if period == "followup" else counts.get(period, 0)
            if not stage_events and not np.isfinite(mean).any():
                ax.text(.5, .5, f"No units meet the {group['min_events_per_unit_period']}-event minimum",
                        ha="center", va="center", transform=ax.transAxes)
            ax.set(xlabel="Seconds from movement onset", title=f"{p_label} (events={stage_events})")
            ax.legend(fontsize="x-small")
        axes[0].set_ylabel("ΔVm (mV)" if group["signal"] == "vm" else "ΔLFP (µV)")
        if time_range is not None:
            pairs = []
            for _, period in enumerate(stage_specs):
                p_key = period[0]
                m_vals = (followup["mean"] if p_key == "followup"
                          else group.get(p_key+"_mean", np.full_like(group["time_s"], np.nan)))
                s_vals = (followup["sem"] if p_key == "followup"
                          else group.get(p_key+"_sem", np.full_like(group["time_s"], np.nan)))
                pairs.extend([(group["time_s"], m_vals - s_vals), (group["time_s"], m_vals + s_vals)])
            _apply_time_range_to_axes(axes, time_range, pairs)
        fig.suptitle(count_title)
    else:
        periods = (*base_periods, "followup") if followup else base_periods
        fig = Figure(figsize=(10, max(5.6, 2.6 * len(periods) + 1.0)), constrained_layout=True)
        axes = fig.subplots(len(periods), 1, sharex=True, squeeze=False).ravel()
        val_unit = "mV" if group["signal"] == "vm" else "µV"
        for ax, period in zip(axes, periods):
            p_label = labels[period]
            matrix = np.asarray([unit.get(period, np.full_like(group["time_s"], np.nan)) for unit in group["units"]], float)
            row_valid = np.isfinite(matrix).any(axis=1) if matrix.ndim == 2 and len(matrix) else np.zeros(0, dtype=bool)
            n_u = int(row_valid.sum())
            n_m = len({u["mouse_id"] for u, ok in zip(group["units"], row_valid) if ok})
            sample_text = format_sample_size(n_u, group["unit_type"], n_m)
            if np.isfinite(matrix).any():
                img = ax.imshow(matrix, aspect="auto", interpolation="none", origin="lower",
                                extent=[group["time_s"][0], group["time_s"][-1], 0, len(matrix)], cmap="coolwarm")
                row_labels = [format_unit_identity(u, group["unit_type"], extra=f"Period: {p_label}")
                              for u in group["units"]]
                tag_unit_heatmap(img, row_labels, group["time_s"], matrix,
                                 value_unit=val_unit, period_label=p_label)
            else:
                ax.text(.5, .5, f"No units meet the {group['min_events_per_unit_period']}-event minimum",
                        ha="center", va="center", transform=ax.transAxes)
            ax.axvline(0, color="black", linestyle="--", label=f"{p_label} eligible ({sample_text})")
            ax.set_ylabel(f"{p_label}\n{group['unit_type']}s")
            if len(matrix):
                ax.set_yticks(np.arange(len(matrix))+.5,
                              [f"#{i+1}" for i in range(len(matrix))], fontsize=7.5)
            ax.legend(loc="upper right", fontsize="x-small", framealpha=.85)
        axes[-1].set_xlabel("Seconds from movement onset")
        if time_range is not None:
            axes[0].set_xlim(time_range)
        fig.suptitle(count_title)
    return fig


def _individual_movement_periods_with_followups(result, record, name, signal):
    periods = dict(record["movement"]["types"][name]["periods"])
    if record.get("linked_followup"):
        return ("followup",), periods
    base_periods = movement_periods(result.get("movement_group_parameters") or record["movement"].get("period_parameters"))
    if "post" in periods and "early" not in periods:
        base_periods = ("pre", "post")
    meta = record["metadata"]
    src_key = (meta.get("path"), meta.get("raw_cell_id"), meta.get("session_id"))
    linked = [
        rec for rec in result.get("records", ())
        if rec.get("linked_followup") and rec.get("movement")
        and (rec["metadata"].get("path"), rec["metadata"].get("raw_cell_id"),
             rec["metadata"].get("baseline_reference", {}).get("session_id")) == src_key
        and rec["movement"].get("types", {}).get(name, {}).get("review") == "approved"
    ]
    if not linked:
        return base_periods, periods
    later_periods = [rec["movement"]["types"][name]["periods"].get("followup") for rec in linked]
    later_periods = [p for p in later_periods if p is not None]
    if not later_periods:
        return base_periods, periods
    if signal == "rate":
        usable = [p for p in later_periods if np.isfinite(p["rate_hz"]) and p["valid_duration_s"] > 0]
        count = int(sum(p["count"] for p in usable))
        duration = float(sum(p["valid_duration_s"] for p in usable))
        periods["followup"] = dict(
            count=count,
            valid_duration_s=duration,
            coverage=float(np.mean([p["coverage"] for p in later_periods])),
            rate_hz=(count / duration if duration > 0 else np.nan),
            reason="",
            traces={},
        )
    else:
        arrays = [np.asarray(p["traces"][signal]["events"], float)
                  for p in later_periods if signal in p.get("traces", {})]
        traces = {}
        if arrays:
            combined = np.concatenate(arrays)
            traces[signal] = dict(count=len(combined), mean=np.mean(combined, axis=0), events=combined)
        periods["followup"] = dict(count=int(sum(p["count"] for p in later_periods)), traces=traces)
    return (*base_periods, "followup"), periods


def movement_individual_figure(result, choice):
    record = result["records"][choice["index"]]
    name, signal = choice["movement_type"], choice["signal"]
    labels = movement_period_labels(result.get("movement_group_parameters") or record["movement"].get("period_parameters"))
    shown_periods, period_map = _individual_movement_periods_with_followups(result, record, name, signal)
    base_periods = tuple(p for p in shown_periods if p != "followup") or movement_periods(result.get("movement_group_parameters"))
    counts = [period_map[p]["count"] if (p in period_map and signal == "rate") else
              period_map.get(p, {}).get("traces", {}).get(signal, {}).get("count", 0) for p in shown_periods]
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
    if record.get("linked_followup"):
        status = f"minimum {minimum}"
    else:
        elig_parts = [f"{labels[p]}={'yes' if _unit_eligible(unit, p, base_periods) else 'no'}" for p in base_periods]
        status = f"unit eligible {', '.join(elig_parts)}; minimum {minimum}"
    if signal == "rate" and not record.get("linked_followup"):
        status += f"; paired={'yes' if unit and unit.get('paired_eligible') else 'no'}"
    count_text = ", ".join(f"{labels[p]}={n}" for p, n in zip(shown_periods, counts))
    title = f"{choice['title']} | recording events {count_text} | {status}"
    if signal == "rate":
        fig = Figure(figsize=(10, 6), constrained_layout=True)
        ax = fig.subplots()
        values = [period_map[p]["rate_hz"] if p in period_map else np.nan for p in shown_periods]
        ax.plot(range(len(values)), values, "o-", color="black")
        ax.set(xticks=range(len(values)), xticklabels=[labels[p] for p in shown_periods],
               ylabel="Events / valid camera second", title=title)
        return fig
    time = record["movement"]["trace_time_s"]
    color_map = {"pre": "#4d4d4d", "post": "#1766a1", "early": "#1766a1", "late": "#c45b20", "followup": "#2a9d8f"}
    fig = Figure(figsize=(max(8.5, 3.8 * len(shown_periods)), 5.5), constrained_layout=True)
    axes = fig.subplots(1, len(shown_periods), sharex=True, sharey=True, squeeze=False).ravel()
    for ax, period in zip(axes, shown_periods):
        trace = period_map.get(period, {}).get("traces", {}).get(signal)
        ev_n = trace["count"] if trace else 0
        if trace and np.isfinite(trace["mean"]).any():
            ax.plot(time, trace["mean"], color=color_map[period], linewidth=1.8,
                    label=f"{labels[period]} ({ev_n} events)")
            ax.legend(fontsize="x-small")
        else:
            ax.text(.5, .5, "No events in this stage", ha="center", va="center", transform=ax.transAxes)
        ax.axvline(0, color="orange", linestyle="--")
        ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
        ax.set(xlabel="Seconds from movement onset", title=f"{labels[period]} ({ev_n} events)")
    axes[0].set_ylabel("ΔVm (mV)" if signal == "vm" else "ΔLFP (µV)")
    time_range = _active_time_range(result, "movement_results")
    if time_range is not None:
        pairs = []
        for period in shown_periods:
            trace = period_map.get(period, {}).get("traces", {}).get(signal)
            if trace and np.isfinite(trace["mean"]).any():
                pairs.append((time, trace["mean"]))
        _apply_time_range_to_axes(axes, time_range, pairs)
    fig.suptitle(title)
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
    valid_units = [u for u, ok in zip(group["units"], valid) if ok]
    mouse_count = len({u["mouse_id"] for u in valid_units})
    sample_text = format_sample_size(len(pairs), group["unit_type"], mouse_count)
    stats = group[metric + "_statistics"]
    unit = "pA" if metric == "rheobase" else "mV" if group["signal"] == "vm" else "µV"
    if metric == "comparison_power":
        unit += "²"
    labels = group.get("period_labels", ["PRE", "POST"])
    for item, pair in zip(valid_units, pairs):
        line, = ax.plot([0, 1], pair, "o-", color="0.65", linewidth=.8, markersize=4)
        line.set_gid(item.get("trial_id"))
        extra = f"{labels[0]}: {pair[0]:.4g} {unit}, {labels[1]}: {pair[1]:.4g} {unit} (Δ = {pair[1]-pair[0]:+.4g} {unit})"
        tag_unit_line(line, format_unit_identity(item, group["unit_type"], extra=extra),
                      individual=True, default_visible=True)
    mean_lbl = f"Mean ± SEM ({sample_text})" if len(pairs) > 1 else f"Mean ({sample_text})"
    if len(pairs):
        ax.errorbar([0, 1], stats["mean"], yerr=stats["sem"] if len(pairs) > 1 else None,
                    fmt="ko-", capsize=4, label=mean_lbl)
        if delta_ax is not None:
            delta = pairs[:, 1]-pairs[:, 0]
            sc = delta_ax.scatter(np.zeros(len(delta)), delta, c="0.55")
            scatter_labels = [format_unit_identity(item, group["unit_type"],
                              extra=f"Δ ({labels[1]} − {labels[0]}): {d:+.4g} {unit}")
                              for item, d in zip(valid_units, delta)]
            tag_unit_scatter(sc, scatter_labels, individual=True, default_visible=True)
            delta_lbl = f"Mean Δ ± SEM ({sample_text})" if len(pairs) > 1 else f"Mean Δ ({sample_text})"
            delta_ax.errorbar([.2], [stats["delta_mean"]], yerr=[stats["delta_sem"]] if len(pairs) > 1 else None,
                              fmt="ko", capsize=4, label=delta_lbl)
            delta_ax.legend(fontsize="x-small")
        ax.legend(fontsize="small")
    else:
        ax.plot([], [], "ko-", label=mean_lbl)
        ax.legend(fontsize="small")
    band_label = f"{group.get('comparison_power_low_hz', 1):g}–{group.get('comparison_power_high_hz', 4):g} Hz power"
    label = dict(mean="Subthreshold Vm", comparison_power=band_label,
                 sd="Within-window SD (ddof=0)", rheobase="Reviewed ramp rheobase")[metric]
    ax.set(xticks=[0, 1], xticklabels=labels, ylabel=label + f" ({unit})")
    if delta_ax is not None:
        delta_ax.axhline(0, color="0.5", linestyle="--", linewidth=.7)
        delta_ax.set(xticks=[0], xticklabels=[labels[1]+" − "+labels[0]], ylabel=f"Change ({unit})", xlim=(-.4, .6))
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


def bin_series(result, choice):
    """Return one comparable fixed-interval curve without altering saved results."""
    individual = choice["kind"] == "individual_bins"
    if choice["kind"] not in {"bins", "individual_bins"}:
        raise ValueError("Select a group or individual interval curve")
    metric = choice["metric"]
    signal = choice["signal"] if individual else result["groups"][choice["index"]]["signal"]
    delta = result.get("display_settings", {}).get("interval_mode", "absolute") == "delta"
    field = metric + "_delta" if delta else metric
    if individual:
        record = result["records"][choice["index"]]
        data = record["signals"][signal]["bins"]
        mean = np.asarray(data.get(field, np.full(len(data["time_s"]), np.nan)), float)
        sem = None
        count = np.isfinite(mean).astype(int)
        label = f"Recording #{choice['index'] + 1} ({record['metadata']['treatment']} {record['metadata']['dose_mg_kg']} mg/kg)"
        u_type = "trial" if signal == "lfp" else "cell"
        sample_text = "n = 1 recording"
        hover_label = format_unit_identity(record["metadata"], u_type)
    else:
        group = result["groups"][choice["index"]]
        if group["signal"] != signal:
            raise ValueError("Interval choice signal does not match its group")
        data = group["bins"]
        summary = data["metrics"][field]
        mean, sem, count = summary["mean"], summary["sem"], summary["contributing_units"]
        label = group_title(group)
        u_type = group["unit_type"]
        n_u, n_m = series_sample_counts(data["units"], lambda u: u["metrics"][field]["values"])
        sample_text = format_sample_size(n_u, u_type, n_m)
        hover_label = None
    return dict(individual=individual, signal=signal, metric=metric, delta=delta, field=field, data=data,
                time=data["time_s"], mean=mean, sem=sem, count=count, label=label,
                unit_type=u_type, sample_text=sample_text, hover_label=hover_label)


def bin_ylabel(series):
    signal, metric, delta, data = series["signal"], series["metric"], series["delta"], series["data"]
    units = "mV" if signal == "vm" else "µV"
    label = f"Δ mean {'subthreshold Vm' if signal == 'vm' else 'LFP'} ({units})"
    if metric == "power":
        unit = "mV²" if signal == "vm" else "µV²"
        label = f"Δ {data['power_low_hz']:g}–{data['power_high_hz']:g} Hz power ({unit})"
    elif metric == "firing_rate":
        label = "Δ Vm firing rate (Hz)"
    return label if delta else label.removeprefix("Δ ")


def _series_unit_matrix(result, choice, series):
    times = np.asarray(series["time"], float)
    if not series["individual"]:
        units = list(series["data"].get("units", ()))
        if not units:
            return [], np.zeros((0, len(times)), float)
        unit_ids = [tuple(u["unit"]) for u in units]
        mat = np.asarray([u["metrics"][series["field"]]["values"] for u in units], float)
        return unit_ids, mat
    meta = result["records"][choice["index"]]["metadata"]
    uid = (meta.get("mouse_id", ""), meta.get("recording_date", ""), meta.get("raw_cell_id", ""), meta.get("session_id", ""))
    return [uid], np.asarray([series["mean"]], float)


def _same_compare_curve(first, second):
    return (
        first.get("kind"),
        first.get("index"),
        first.get("signal"),
        first.get("metric"),
    ) == (
        second.get("kind"),
        second.get("index"),
        second.get("signal"),
        second.get("metric"),
    )


def _compare_length_mode(first, second, length_mode=None):
    first_mode = first.get("length_mode")
    second_mode = second.get("length_mode")
    if length_mode is None:
        if first_mode and second_mode and first_mode != second_mode:
            raise ValueError("Compared curves must use the same analysis length mode")
        mode = first_mode or second_mode or "full"
    else:
        if (first_mode and first_mode != length_mode) or (second_mode and second_mode != length_mode):
            raise ValueError("Compared curves must use the same analysis length mode")
        mode = length_mode
    if mode not in {"full", "shortest"}:
        raise ValueError(f"Unknown compare length mode: {mode}")
    return mode


def _side_post_onset_endpoints(result, choice, series, series_key):
    """Return (last_center_s, last_end_s) for each contributing primary recording in one compare side."""
    signal = series["signal"]
    field = series["field"]

    def _extract_endpoints(container):
        t = np.asarray(container.get("time_s", ()), float)
        ends = np.asarray(container.get("end_s", t), float)
        vals = np.asarray(container.get(field, ()), float)
        if not len(t) or len(vals) != len(t) or len(ends) != len(t):
            return None
        valid = (t >= -1e-9) & np.isfinite(vals)
        if not valid.any():
            return None
        last_idx = int(np.flatnonzero(valid)[-1])
        return (float(t[last_idx]), float(ends[last_idx]))

    if series["individual"]:
        records = result.get("records", ())
        idx = choice.get("index")
        if idx is not None and 0 <= idx < len(records):
            container = records[idx].get("signals", {}).get(signal, {}).get(series_key) or series["data"]
        else:
            container = series["data"]
        ep = _extract_endpoints(container)
        return [ep] if ep is not None else []

    group = result["groups"][choice["index"]]
    units = series["data"].get("units", ())
    included = {tuple(u["unit"]) for u in units}
    exclusions = GroupExclusions.from_value(result.get("group_exclusions"))
    endpoints = []
    seen_units = set()
    for record in result.get("records", ()):
        if record.get("linked_followup"):
            continue
        meta = record.get("metadata", {})
        if signal not in record.get("signals", {}):
            continue
        if not exclusions.includes(meta, signal) or not matches_group(meta, group):
            continue
        uid = group_unit(meta, signal)
        if uid not in included:
            continue
        container = record["signals"][signal].get(series_key)
        if container is None:
            continue
        ep = _extract_endpoints(container)
        if ep is not None:
            endpoints.append(ep)
            seen_units.add(uid)
    data_times = np.asarray(series["data"].get("time_s", ()), float)
    data_ends = np.asarray(series["data"].get("end_s", data_times), float)
    for u in units:
        uid = tuple(u["unit"])
        if uid in seen_units:
            continue
        u_vals = np.asarray(u.get("metrics", {}).get(field, {}).get("values", ()), float)
        if len(u_vals) != len(data_times):
            continue
        valid = (data_times >= -1e-9) & np.isfinite(u_vals)
        if valid.any():
            last_idx = int(np.flatnonzero(valid)[-1])
            endpoints.append((float(data_times[last_idx]), float(data_ends[last_idx])))
    return endpoints


def _shortest_recording_cutoff(result, first, left, second, right, series_key):
    ep_a = _side_post_onset_endpoints(result, first, left, series_key)
    ep_b = _side_post_onset_endpoints(result, second, right, series_key)
    if not ep_a or not ep_b:
        return None, None
    return min(ep_a + ep_b, key=lambda pair: (pair[0], pair[1]))


def _truncate_compare_series(series, cutoff_center_s):
    times = np.asarray(series["time"], float)
    mask = times < -1e-9 if cutoff_center_s is None else times <= cutoff_center_s + 1e-9
    sliced = dict(series)
    sliced["time"] = times[mask]
    sliced["mean"] = np.asarray(series["mean"], float)[mask]
    sliced["sem"] = np.asarray(series["sem"], float)[mask] if series["sem"] is not None else None
    sliced["count"] = np.asarray(series["count"])[mask]
    if not series["individual"]:
        field = series["field"]
        n_u, n_m = series_sample_counts(
            series["data"].get("units", ()),
            lambda u: np.asarray(u["metrics"][field]["values"], float)[mask],
        )
        sliced["sample_text"] = format_sample_size(n_u, series["unit_type"], n_m)
    return sliced, mask


def _build_compare_pvalue_grid(fig, n_cols=1, *, sharex_cols=True, sharey_cols=False):
    """Create trace axes first, flush p-value strips below, and right-side p-value colorbar last."""
    gs = fig.add_gridspec(
        2,
        n_cols + 1,
        height_ratios=[6.8, 0.72],
        width_ratios=[1.0] * n_cols + [0.04],
        hspace=0.04,
        wspace=0.06,
    )
    try:
        engine = fig.get_layout_engine()
        if engine is not None:
            engine.set(h_pad=0.02, w_pad=0.03, hspace=0.02, wspace=0.02)
    except Exception:
        pass
    trace_axes = []
    for c in range(n_cols):
        kw = {}
        if c > 0 and sharex_cols:
            kw["sharex"] = trace_axes[0]
        if c > 0 and sharey_cols:
            kw["sharey"] = trace_axes[0]
        trace_axes.append(fig.add_subplot(gs[0, c], **kw))
    strip_axes = []
    for c in range(n_cols):
        p_ax = fig.add_subplot(gs[1, c], sharex=trace_axes[c])
        trace_axes[c].tick_params(labelbottom=False)
        strip_axes.append(p_ax)
    cax = fig.add_subplot(gs[0, n_cols])
    draw_pvalue_colorbar(fig, cax)
    return trace_axes, strip_axes, cax


def _prepare_compare_series_and_stats(result, first, left, second, right, series_key, length_mode=None):
    mode = _compare_length_mode(first, second, length_mode)
    ids_a, mat_a = _series_unit_matrix(result, first, left)
    ids_b, mat_b = _series_unit_matrix(result, second, right)
    time_key = "intervals" if series_key == "bins" else "vm"
    stat_key = "bins" if series_key == "bins" else "moving"
    time_range = _active_time_range(result, time_key)
    stat_bin_s = _active_stat_bin(result, stat_key)
    if mode == "full":
        mask_a = np.ones(len(left["time"]), dtype=bool)
        mask_b = np.ones(len(right["time"]), dtype=bool)
        binned = _binned_compare_stats_core(
            left["time"], ids_a, mat_a, right["time"], ids_b, mat_b, stat_bin_s,
            unit_type=left["unit_type"], anchor=0.0, x_range=time_range,
        )
        stats = series_two_group_stats(
            left["time"], ids_a, mat_a, right["time"], ids_b, mat_b,
            unit_type=left["unit_type"], window_bounds=time_range,
        )
        stats["pointwise_times"] = binned["centers"]
        stats["pointwise_p_values"] = binned["p_values"]
        stats["pointwise_tested"] = binned["n_valid"]
        stats["pointwise_sig_count"] = binned["n_sig_05"]
        return left, mask_a, right, mask_b, stats, binned, time_range, mode, None
    cutoff_center_s, cutoff_end_s = _shortest_recording_cutoff(result, first, left, second, right, series_key)
    left, mask_a = _truncate_compare_series(left, cutoff_center_s)
    right, mask_b = _truncate_compare_series(right, cutoff_center_s)
    mat_a = mat_a[:, mask_a]
    mat_b = mat_b[:, mask_b]
    bounds = (0.0, cutoff_center_s) if cutoff_center_s is not None else (1.0, -1.0)
    if time_range is not None and cutoff_center_s is not None:
        bounds = (max(bounds[0], time_range[0]), min(bounds[1], time_range[1]))
    binned = _binned_compare_stats_core(
        left["time"], ids_a, mat_a, right["time"], ids_b, mat_b, stat_bin_s,
        unit_type=left["unit_type"], anchor=0.0, x_range=bounds,
    )
    stats = series_two_group_stats(
        left["time"], ids_a, mat_a, right["time"], ids_b, mat_b,
        unit_type=left["unit_type"], window_bounds=bounds, pointwise_window_bounds=bounds,
    )
    return left, mask_a, right, mask_b, stats, binned, time_range, mode, cutoff_end_s


def bin_compare_figure(result, first, second, length_mode=None):
    left, right = bin_series(result, first), bin_series(result, second)
    if (left["signal"], left["metric"]) != (right["signal"], right["metric"]):
        raise ValueError("Comparison curves must have the same signal and metric")
    if _same_compare_curve(first, second):
        raise ValueError("Choose two different interval curves")
    left, mask_a, right, mask_b, stats, binned, time_range, mode, cutoff_end_s = _prepare_compare_series_and_stats(
        result, first, left, second, right, "bins", length_mode=length_mode
    )
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    [ax], [p_ax], _ = _build_compare_pvalue_grid(fig, n_cols=1)
    mean_sem_pairs = []
    for series, color in ((left, "#1766a1"), (right, "#c45b20")):
        curve_line, = ax.plot(
            series["time"],
            series["mean"],
            "o-",
            color=color,
            markersize=3,
            linewidth=1.6,
            zorder=3,
            label=f"{series['label']} ({series['sample_text']})",
        )
        mean_sem_pairs.append((series["time"], series["mean"]))
        if series["individual"] and series.get("hover_label"):
            tag_unit_line(curve_line, series["hover_label"], individual=False, default_visible=True)
        if series["sem"] is not None:
            ax.fill_between(series["time"], series["mean"]-series["sem"],
                            series["mean"]+series["sem"], color=color, alpha=.15, zorder=2)
            mean_sem_pairs.extend([
                (series["time"], series["mean"] - series["sem"]),
                (series["time"], series["mean"] + series["sem"]),
            ])
    for series, mask, color in ((left, mask_a, "#1766a1"), (right, mask_b, "#c45b20")):
        if not series["individual"]:
            for unit in series["data"].get("units", ()):
                u_vals = np.asarray(unit["metrics"][series["field"]]["values"], dtype=float)[mask]
                if u_vals.size and np.isfinite(u_vals).any():
                    u_line, = ax.plot(series["time"], u_vals, color=color, linewidth=.75, alpha=.32, zorder=1.5)
                    tag_unit_line(u_line, format_unit_identity(unit, series["unit_type"], extra=series["label"]),
                                  individual=True, default_visible=False)
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    if left["delta"] or left["metric"] != "mean":
        ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
    draw_pvalue_strip(p_ax, binned["edges"], binned["p_values"], zero_line=True, zero_color=".5")
    stat_text = _format_nonparametric_stat_text(stats, label="Post-onset")
    mode_label = "Δ from PRE baseline" if left["delta"] else "absolute"
    length_suffix = (
        f"; matched ≤ {cutoff_end_s:g} s" if cutoff_end_s is not None
        else "; matched: no post-onset data"
    ) if mode == "shortest" else ""
    ax.set(ylabel=bin_ylabel(left),
           title=f"Fixed-interval {left['metric'].replace('_', ' ')} comparison ({mode_label}{length_suffix}) | {stat_text}")
    p_ax.set_xlabel("Seconds from first measured infusion onset")
    _apply_time_range_to_axes([ax], time_range, mean_sem_pairs)
    ax.legend(fontsize="small")
    return fig


def _infusion_timing(meta, info):
    sweep_iso = str(info.get("sweep_start_iso") or meta.get("acquisition_start") or "").strip()
    if not sweep_iso:
        for candidate in (meta.get("session_id", ""), meta.get("source_recording_id", "")):
            match = re.search(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})", str(candidate))
            if match:
                date_part, hh, mm, ss = match.groups()
                sweep_iso = f"{date_part}T{hh}:{mm}:{ss}"
                break
    onset_iso = str(info.get("infusion_onset_iso") or "").strip()
    offset_iso = str(info.get("infusion_offset_iso") or "").strip()
    onset_dt = offset_dt = None
    if onset_iso:
        try:
            onset_dt = datetime.fromisoformat(onset_iso)
        except ValueError:
            onset_dt = None
    if offset_iso:
        try:
            offset_dt = datetime.fromisoformat(offset_iso)
        except ValueError:
            offset_dt = None
    if (onset_dt is None or offset_dt is None) and sweep_iso:
        try:
            sweep_dt = datetime.fromisoformat(sweep_iso)
            onset_s = float(info.get("onset_from_sweep_start_s", np.nan))
            if not np.isfinite(onset_s):
                onset_s = max(0.0, -float(info.get("recording_start_from_onset_s", 0.0)))
            offset_s = float(info.get("offset_from_sweep_start_s", np.nan))
            if not np.isfinite(offset_s):
                offset_s = onset_s + max(0.0, float(info.get("infusion_duration_s", 0.0)))
            if onset_dt is None and np.isfinite(onset_s):
                onset_dt = sweep_dt + timedelta(seconds=onset_s)
                onset_iso = onset_dt.isoformat()
            if offset_dt is None and np.isfinite(offset_s):
                offset_dt = sweep_dt + timedelta(seconds=offset_s)
                offset_iso = offset_dt.isoformat()
        except ValueError:
            pass
    return sweep_iso, onset_iso, offset_iso, onset_dt, offset_dt


def _cell_sort_key(entry):
    meta = entry["meta"]
    rec_match = re.search(r"R(\d+)", str(meta.get("session_id", "")))
    rec_num = int(rec_match.group(1)) if rec_match else 10**9
    raw_id = str(meta.get("raw_cell_id", ""))
    cell_num = int(raw_id) if raw_id.isdigit() else 10**9
    return (
        entry["onset_iso"] or entry["sweep_iso"] or "9999",
        rec_num,
        cell_num,
        raw_id,
        str(meta.get("session_id", "")),
    )


INTERVAL_GROUP_METRICS = (
    ("interval_onset_to_onset_min", "Onset-to-onset"),
    ("interval_prev_offset_to_onset_min", "Prev end-to-onset"),
    ("valid_post_onset_duration_min", "Post-onset Vm"),
)
INTERVAL_METRIC_LABELS = {
    "interval_onset_to_onset_min": "Onset-to-onset interval (min)",
    "interval_prev_offset_to_onset_min": "Prev offset-to-onset interval (min)",
    "valid_post_onset_duration_min": "Valid post-infusion Vm duration (min)",
}
INFUSION_SUBGROUP_LABELS = {
    "first_drug": "First drug infusion",
    "subsequent_drug": "Subsequent drug infusion",
    "saline": "Saline",
}
INFUSION_SUBGROUP_ORDER = {
    "first_drug": 0,
    "subsequent_drug": 1,
    "saline": 2,
}


def _is_saline_treatment(treatment):
    return str(treatment or "").strip().casefold() == "saline"


def nonparametric_two_group_stats(values_a, units_a, values_b, units_b, *, unit_type="cell", allow_paired=False):
    """Compare two unit-level arrays using Mann-Whitney U (independent) or Wilcoxon (paired)."""
    def _clean(values, units):
        ordered, seen = [], {}
        for val, unit in zip(values, units):
            val = float(val)
            if not np.isfinite(val):
                continue
            key = tuple(unit) if isinstance(unit, (list, tuple)) else (str(unit),)
            if key in seen:
                continue
            seen[key] = val
            ordered.append((key, val))
        arr = np.asarray([v for _, v in ordered], float)
        return dict(
            keys=[k for k, _ in ordered],
            by_key=seen,
            values=arr,
            n=len(arr),
            mouse_count=len({k[0] for k in seen if k}),
            mean=float(np.mean(arr)) if len(arr) else np.nan,
            sem=float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else np.nan,
        )

    a = _clean(values_a, units_a)
    b = _clean(values_b, units_b)
    shared = sorted(set(a["by_key"]) & set(b["by_key"]))
    result = dict(
        first=a,
        second=b,
        unit_type=unit_type,
        shared_units=[list(u) for u in shared],
        difference_second_minus_first=(b["mean"] - a["mean"]) if (a["n"] and b["n"]) else np.nan,
        test="Two-sided Mann–Whitney U",
        adjustment="none (unadjusted)",
        statistic=np.nan,
        p_value=np.nan,
        test_status="Insufficient units (need at least 2 per group)",
    )
    if shared:
        paired_possible = allow_paired or unit_type == "mouse"
        if paired_possible and len(shared) >= 2 and (allow_paired or len(shared) == a["n"] == b["n"]):
            left = np.asarray([a["by_key"][u] for u in shared], float)
            right = np.asarray([b["by_key"][u] for u in shared], float)
            delta = right - left
            result["test"] = "Two-sided paired Wilcoxon signed-rank"
            if np.all(delta == 0):
                result.update(statistic=0.0, p_value=1.0, test_status="All paired differences are zero")
            else:
                res = wilcoxon(left, right, alternative="two-sided")
                result.update(statistic=float(res.statistic), p_value=float(res.pvalue), test_status="ok")
            return result
        if unit_type == "cell":
            result["test_status"] = "Groups share cells; independent test unavailable"
            return result
        if len(shared) >= 2 and unit_type in {"mouse", "trial"}:
            left = np.asarray([a["by_key"][u] for u in shared], float)
            right = np.asarray([b["by_key"][u] for u in shared], float)
            delta = right - left
            result["test"] = "Two-sided paired Wilcoxon signed-rank (shared mice)"
            if np.all(delta == 0):
                result.update(statistic=0.0, p_value=1.0, test_status="All paired differences are zero")
            else:
                res = wilcoxon(left, right, alternative="two-sided")
                result.update(statistic=float(res.statistic), p_value=float(res.pvalue), test_status="ok")
            return result
        result["test_status"] = "Groups share biological units; independent test unavailable"
        return result
    if min(a["n"], b["n"]) >= 2:
        res = mannwhitneyu(a["values"], b["values"], alternative="two-sided", method="auto")
        result.update(statistic=float(res.statistic), p_value=float(res.pvalue), test_status="ok")
    return result


def series_two_group_stats(times_a, units_a_ids, mat_a, times_b, units_b_ids, mat_b,
                           *, unit_type="cell", window_bounds=None, pointwise_window_bounds=None):
    """Compare two time-series or spectral groups on post-onset summary means and per-bin points."""
    times_a = np.asarray(times_a, float)
    times_b = np.asarray(times_b, float)
    mat_a = np.asarray(mat_a, float)
    mat_b = np.asarray(mat_b, float)
    if window_bounds is None:
        mask_a = times_a >= 0.0
        mask_b = times_b >= 0.0
        if not mask_a.any():
            mask_a = np.ones(len(times_a), dtype=bool)
        if not mask_b.any():
            mask_b = np.ones(len(times_b), dtype=bool)
    else:
        lo, hi = window_bounds
        mask_a = (times_a >= lo - 1e-9) & (times_a <= hi + 1e-9)
        mask_b = (times_b >= lo - 1e-9) & (times_b <= hi + 1e-9)
    vals_a = [float(np.nanmean(row[mask_a])) if mask_a.any() and np.isfinite(row[mask_a]).any() else np.nan for row in mat_a]
    vals_b = [float(np.nanmean(row[mask_b])) if mask_b.any() and np.isfinite(row[mask_b]).any() else np.nan for row in mat_b]
    overall = nonparametric_two_group_stats(vals_a, units_a_ids, vals_b, units_b_ids, unit_type=unit_type)
    # Pointwise Mann-Whitney U (or Wilcoxon if same units) across overlapping grid points.
    common_t, ia, ib = np.intersect1d(np.round(times_a, 9), np.round(times_b, 9), return_indices=True)
    if pointwise_window_bounds is not None:
        pw_lo, pw_hi = pointwise_window_bounds
        pw_mask = (common_t >= pw_lo - 1e-9) & (common_t <= pw_hi + 1e-9)
        common_t, ia, ib = common_t[pw_mask], ia[pw_mask], ib[pw_mask]
    point_p = np.full(len(common_t), np.nan)
    sig_mask = np.zeros(len(common_t), dtype=bool)
    for k, (idx_a, idx_b) in enumerate(zip(ia, ib)):
        va = mat_a[:, idx_a] if len(mat_a) else np.array([])
        vb = mat_b[:, idx_b] if len(mat_b) else np.array([])
        pt = nonparametric_two_group_stats(va, units_a_ids, vb, units_b_ids, unit_type=unit_type)
        point_p[k] = pt["p_value"]
        sig_mask[k] = np.isfinite(point_p[k]) and point_p[k] < 0.05
    tested = int(np.isfinite(point_p).sum())
    overall["pointwise_times"] = common_t
    overall["pointwise_p_values"] = point_p
    overall["pointwise_tested"] = tested
    overall["pointwise_sig_count"] = int(sig_mask.sum())
    return overall


def _format_nonparametric_stat_text(stats, label="Summary"):
    if np.isfinite(stats.get("p_value", np.nan)):
        text = f"{stats['test']}: p={stats['p_value']:.4g}"
    else:
        text = stats.get("test_status", "Unavailable")
    tested = stats.get("pointwise_tested", 0)
    if tested:
        text += f" | sig. bins (p<0.05): {stats['pointwise_sig_count']}/{tested}"
    return text


DEFAULT_COMPARE_STAT_BINS = {
    "movement_trace": 0.05,
    "movement_bins": 5.0,
    "bins": 5.0,
    "moving": 5.0,
    "power_series": 5.0,
    "psd": 1.0,
    "fp": 5.0,
}

DEFAULT_TIME_RANGES = {
    "movement_results": {"full": True, "start_s": -2.0, "end_s": 5.0},
    "movement_rates": {"full": True, "start_s": -60.0, "end_s": 300.0},
    "intervals": {"full": True, "start_s": -60.0, "end_s": 300.0},
    "vm": {"full": True, "start_s": -60.0, "end_s": 300.0},
    "power": {"full": True, "start_s": -60.0, "end_s": 300.0},
    "pupil": {"full": True, "start_s": -60.0, "end_s": 300.0},
    "fp": {"full": True, "start_s": -60.0, "end_s": 300.0},
}


def _active_time_range(result, key):
    cfg = result.get("display_settings", {}).get("time_ranges", {}).get(key)
    if not isinstance(cfg, dict) or cfg.get("full", True):
        return None
    try:
        start_s = float(cfg["start_s"])
        end_s = float(cfg["end_s"])
    except (KeyError, TypeError, ValueError):
        return None
    if np.isfinite(start_s) and np.isfinite(end_s) and end_s > start_s:
        return (start_s, end_s)
    return None


def _active_stat_bin(result, key):
    default_val = float(DEFAULT_COMPARE_STAT_BINS[key])
    val = result.get("display_settings", {}).get("compare_stat_bins", {}).get(key, default_val)
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default_val
    return num if np.isfinite(num) and num > 0 else default_val


def _slice_series_for_range(x_vals, y_arrays, time_range):
    if time_range is None:
        return [np.asarray(arr, float) for arr in y_arrays]
    x_arr = np.asarray(x_vals, float)
    t_lo, t_hi = float(time_range[0]), float(time_range[1])
    mask = np.isfinite(x_arr) & (x_arr >= t_lo - 1e-9) & (x_arr <= t_hi + 1e-9)
    out = []
    for arr in y_arrays:
        y = np.asarray(arr, float)
        if len(y) == len(x_arr):
            out.append(y[mask])
        else:
            out.append(y)
    return out


def _apply_time_range_to_axes(axes, time_range, series_pairs=None, *, nonneg=False):
    if time_range is None:
        return
    t_lo, t_hi = float(time_range[0]), float(time_range[1])
    for ax in axes:
        ax.set_xlim(t_lo, t_hi)
    if series_pairs:
        chunks = []
        for x_vals, y_vals in series_pairs:
            if y_vals is None:
                continue
            chunks.extend(_slice_series_for_range(x_vals, [y_vals], time_range))
        _set_mean_sem_ylim(axes, chunks, nonneg=nonneg)
    else:
        chunks = []
        for ax in axes:
            for line in ax.lines:
                if not line.get_visible() or line.get_linestyle() in {":", "--"} and len(line.get_xdata()) == 2:
                    continue
                xd = np.asarray(line.get_xdata(), float)
                yd = np.asarray(line.get_ydata(), float)
                if len(xd) == len(yd) and len(xd) > 2:
                    m = np.isfinite(xd) & np.isfinite(yd) & (xd >= t_lo - 1e-9) & (xd <= t_hi + 1e-9)
                    if m.any():
                        chunks.append(yd[m])
        _set_mean_sem_ylim(axes, chunks, nonneg=nonneg)


def _safe_nanmean_rows(sub_mat):
    out = np.full(len(sub_mat), np.nan, dtype=float)
    if sub_mat.size == 0 or sub_mat.shape[1] == 0:
        return out
    finite_mask = np.isfinite(sub_mat)
    row_ok = finite_mask.any(axis=1)
    if row_ok.any():
        sums = np.where(finite_mask[row_ok], sub_mat[row_ok], 0.0).sum(axis=1)
        counts = finite_mask[row_ok].sum(axis=1)
        out[row_ok] = sums / counts
    return out


def _binned_compare_stats_core(
    times_a, ids_a, mat_a, times_b, ids_b, mat_b, bin_width,
    *, unit_type="cell", allow_paired=False, anchor=0.0, x_range=None,
):
    w = float(bin_width)
    if not np.isfinite(w) or w <= 0:
        raise ValueError("Compare stat bin width must be positive and finite")
    times_a = np.asarray(times_a, float)
    times_b = np.asarray(times_b, float)
    mat_a = np.asarray(mat_a, float)
    mat_b = np.asarray(mat_b, float)
    finite_x = [arr[np.isfinite(arr)] for arr in (times_a, times_b) if len(arr)]
    if x_range is not None:
        x_lo, x_hi = float(x_range[0]), float(x_range[1])
        if finite_x:
            all_x = np.concatenate(finite_x)
            if all_x.size:
                x_lo = max(x_lo, float(np.min(all_x)))
                x_hi = min(x_hi, float(np.max(all_x)))
    elif finite_x and any(len(a) for a in finite_x):
        all_x = np.concatenate([a for a in finite_x if len(a)])
        x_lo, x_hi = float(np.min(all_x)), float(np.max(all_x))
    else:
        return dict(
            edges=np.array([], float), centers=np.array([], float), p_values=np.array([], float),
            n_first=np.array([], int), n_second=np.array([], int),
            min_p=np.nan, n_sig_05=0, n_valid=0, bin_width=w, test_name="Two-sided Mann–Whitney U",
        )
    if not np.isfinite(x_lo) or not np.isfinite(x_hi):
        edges = np.array([], float)
    else:
        if x_hi <= x_lo:
            k_min = int(np.floor((x_lo - anchor) / w + 1e-12))
            k_max = k_min + 1
        else:
            k_min = int(np.floor((x_lo - anchor) / w + 1e-12))
            k_max = int(np.ceil((x_hi - anchor) / w - 1e-12))
            if k_max <= k_min:
                k_max = k_min + 1
        edges = float(anchor) + np.arange(k_min, k_max + 1, dtype=float) * w
    n_bins = max(0, len(edges) - 1)
    centers = 0.5 * (edges[:-1] + edges[1:]) if n_bins else np.array([], float)
    p_values = np.full(n_bins, np.nan, dtype=float)
    n_first = np.zeros(n_bins, dtype=int)
    n_second = np.zeros(n_bins, dtype=int)
    test_names = []
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        if k == n_bins - 1:
            ma = (times_a >= lo - 1e-12) & (times_a <= hi + 1e-12)
            mb = (times_b >= lo - 1e-12) & (times_b <= hi + 1e-12)
        else:
            ma = (times_a >= lo - 1e-12) & (times_a < hi - 1e-12)
            mb = (times_b >= lo - 1e-12) & (times_b < hi - 1e-12)
        va = _safe_nanmean_rows(mat_a[:, ma]) if (len(mat_a) and ma.any()) else np.array([], float)
        vb = _safe_nanmean_rows(mat_b[:, mb]) if (len(mat_b) and mb.any()) else np.array([], float)
        ids_a_use = ids_a if len(va) == len(ids_a) else []
        ids_b_use = ids_b if len(vb) == len(ids_b) else []
        res = nonparametric_two_group_stats(va, ids_a_use, vb, ids_b_use, unit_type=unit_type, allow_paired=allow_paired)
        p_values[k] = res["p_value"]
        n_first[k] = res["first"]["n"]
        n_second[k] = res["second"]["n"]
        if np.isfinite(res["p_value"]):
            test_names.append(res["test"])
    valid_p = p_values[np.isfinite(p_values)]
    return dict(
        edges=edges,
        centers=centers,
        p_values=p_values,
        n_first=n_first,
        n_second=n_second,
        min_p=float(np.min(valid_p)) if valid_p.size else np.nan,
        n_sig_05=int(np.sum(valid_p < 0.05)),
        n_valid=int(valid_p.size),
        bin_width=w,
        test_name=test_names[0] if test_names else "Two-sided Mann–Whitney U",
    )


def binned_series_two_group_stats(x, first_values, second_values, bin_width, paired=False, *, anchor=0.0, x_range=None):
    """Compare two unit-by-time/frequency matrices within non-overlapping bins anchored at `anchor`."""
    mat_a = np.asarray(first_values, float)
    mat_b = np.asarray(second_values, float)
    if mat_a.ndim == 1:
        mat_a = mat_a[np.newaxis, :]
    if mat_b.ndim == 1:
        mat_b = mat_b[np.newaxis, :]
    if paired and len(mat_a) != len(mat_b):
        raise ValueError("Paired binned comparison requires equal row counts in first_values and second_values")
    ids_a = [("U", i) for i in range(len(mat_a))]
    ids_b = ids_a if paired else [("B", j) for j in range(len(mat_b))]
    return _binned_compare_stats_core(
        x, ids_a, mat_a, x, ids_b, mat_b, bin_width,
        unit_type="mouse" if paired else "cell", allow_paired=bool(paired),
        anchor=anchor, x_range=x_range,
    )


def draw_pvalue_strip(ax, edges, p_values, *, vmin=0.001, vmax=1.0, cmap_name="jet_r",
                      zero_line=True, zero_color="orange"):
    """Draw a flush horizontal p-value heatmap strip using log-scaled jet_r (0.001..1.0)."""
    edges = np.asarray(edges, float)
    p_vals = np.asarray(p_values, float)
    mesh = None
    if len(edges) >= 2 and len(p_vals) == len(edges) - 1:
        clipped = np.where(np.isfinite(p_vals), np.clip(p_vals, vmin, vmax), vmax)
        mesh = ax.pcolormesh(
            edges,
            np.array([0.0, 1.0]),
            clipped[np.newaxis, :],
            cmap=cmap_name,
            norm=LogNorm(vmin=vmin, vmax=vmax),
            shading="flat",
        )
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.set_ylabel("p", rotation=0, labelpad=10, va="center", ha="right")
    if zero_line:
        ax.axvline(0.0, color=zero_color, linestyle="--", linewidth=1.0, zorder=4)
    ax._is_pvalue_strip = True
    return mesh


def draw_pvalue_colorbar(fig, cax, *, vmin=0.001, vmax=1.0, cmap_name="jet_r"):
    """Draw a vertical p-value colorbar with log-spaced ticks at 0.001, 0.01, and 0.05."""
    norm = LogNorm(vmin=vmin, vmax=vmax)
    sm = ScalarMappable(norm=norm, cmap=colormaps[cmap_name])
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="vertical")
    ticks = [0.001, 0.01, 0.05]
    cax.yaxis.set_major_locator(FixedLocator(ticks))
    cax.yaxis.set_major_formatter(FixedFormatter(["0.001", "0.01", "0.05"]))
    cax.minorticks_off()
    cax.tick_params(which="both", length=3, labelsize=8)
    cax.set_title("p value", fontsize=9, pad=4)
    cax._is_pvalue_colorbar = True
    return cb


def recording_interval_rows(result, group_index=None, *, include_segments=False, subgroup=None):
    """Collect consecutive inter-cell infusion intervals and per-recording post-infusion Vm coverage."""
    from .infusion_group_membership import cell_identity
    exclusions = GroupExclusions.from_value(result.get("group_exclusions"))
    group = result["groups"][group_index] if group_index is not None else None
    by_mouse_date = defaultdict(list)
    for record in result["records"]:
        if record.get("linked_followup"):
            continue
        vm = record.get("signals", {}).get("vm")
        if not vm or "post_infusion_interval" not in vm:
            continue
        meta = record["metadata"]
        if not has_valid_group_metadata(meta, "vm"):
            continue
        info = vm["post_infusion_interval"]
        sweep_iso, onset_iso, offset_iso, onset_dt, offset_dt = _infusion_timing(meta, info)
        by_mouse_date[(meta.get("mouse_id", ""), meta.get("recording_date", ""))].append(
            dict(
                cell_key=cell_identity(meta),
                meta=meta,
                sweep_iso=sweep_iso,
                onset_iso=onset_iso,
                offset_iso=offset_iso,
                onset_dt=onset_dt,
                offset_dt=offset_dt,
            )
        )
    consecutive_by_cell = {}
    for _, entries in by_mouse_date.items():
        ordered_cells = []
        seen_cells = set()
        for entry in sorted(entries, key=_cell_sort_key):
            if entry["cell_key"] in seen_cells:
                continue
            seen_cells.add(entry["cell_key"])
            ordered_cells.append(entry)
        seen_prior_drug = False
        for idx, curr in enumerate(ordered_cells):
            curr_treatment = str(curr["meta"].get("treatment", ""))
            if _is_saline_treatment(curr_treatment):
                curr_subgroup = "saline"
            elif idx == 0 or not seen_prior_drug:
                curr_subgroup = "first_drug"
                seen_prior_drug = True
            else:
                curr_subgroup = "subsequent_drug"
                seen_prior_drug = True
            if idx == 0:
                consecutive_by_cell[curr["cell_key"]] = dict(
                    infusion_order=1,
                    infusion_subgroup=curr_subgroup,
                    infusion_subgroup_label=INFUSION_SUBGROUP_LABELS[curr_subgroup],
                    infusion_onset_iso=curr["onset_iso"],
                    infusion_offset_iso=curr["offset_iso"],
                    previous_cell_id="",
                    previous_session_id="",
                    previous_treatment="",
                    previous_dose_mg_kg="",
                    previous_infusion_onset_iso="",
                    previous_infusion_offset_iso="",
                    interval_onset_to_onset_s=np.nan,
                    interval_onset_to_onset_min=np.nan,
                    interval_prev_offset_to_onset_s=np.nan,
                    interval_prev_offset_to_onset_min=np.nan,
                )
            else:
                prev = ordered_cells[idx - 1]
                onset_to_onset_s = (
                    float((curr["onset_dt"] - prev["onset_dt"]).total_seconds())
                    if curr["onset_dt"] is not None and prev["onset_dt"] is not None
                    else np.nan
                )
                prev_offset_to_onset_s = (
                    float((curr["onset_dt"] - prev["offset_dt"]).total_seconds())
                    if curr["onset_dt"] is not None and prev["offset_dt"] is not None
                    else np.nan
                )
                consecutive_by_cell[curr["cell_key"]] = dict(
                    infusion_order=idx + 1,
                    infusion_subgroup=curr_subgroup,
                    infusion_subgroup_label=INFUSION_SUBGROUP_LABELS[curr_subgroup],
                    infusion_onset_iso=curr["onset_iso"],
                    infusion_offset_iso=curr["offset_iso"],
                    previous_cell_id=str(prev["meta"].get("raw_cell_id", "")),
                    previous_session_id=str(prev["meta"].get("session_id", "")),
                    previous_treatment=str(prev["meta"].get("treatment", "")),
                    previous_dose_mg_kg=prev["meta"].get("dose_mg_kg", ""),
                    previous_infusion_onset_iso=prev["onset_iso"],
                    previous_infusion_offset_iso=prev["offset_iso"],
                    interval_onset_to_onset_s=onset_to_onset_s,
                    interval_onset_to_onset_min=(
                        onset_to_onset_s / 60.0 if np.isfinite(onset_to_onset_s) else np.nan
                    ),
                    interval_prev_offset_to_onset_s=prev_offset_to_onset_s,
                    interval_prev_offset_to_onset_min=(
                        prev_offset_to_onset_s / 60.0 if np.isfinite(prev_offset_to_onset_s) else np.nan
                    ),
                )
    rows = []
    for record in result["records"]:
        vm = record.get("signals", {}).get("vm")
        if not vm or "post_infusion_interval" not in vm:
            continue
        meta = record["metadata"]
        if not has_valid_group_metadata(meta, "vm"):
            continue
        reason = exclusions.reason(meta, "vm")
        if group is not None and (reason or not matches_group(meta, group)):
            continue
        info = vm["post_infusion_interval"]
        _, onset_iso, offset_iso, _, _ = _infusion_timing(meta, info)
        cell_key = cell_identity(meta)
        fallback_sub = "saline" if _is_saline_treatment(meta.get("treatment")) else "first_drug"
        inter_cell = consecutive_by_cell.get(
            cell_key,
            dict(
                infusion_order=0,
                infusion_subgroup=fallback_sub,
                infusion_subgroup_label=INFUSION_SUBGROUP_LABELS[fallback_sub],
                infusion_onset_iso=onset_iso,
                infusion_offset_iso=offset_iso,
                previous_cell_id="",
                previous_session_id="",
                previous_treatment="",
                previous_dose_mg_kg="",
                previous_infusion_onset_iso="",
                previous_infusion_offset_iso="",
                interval_onset_to_onset_s=np.nan,
                interval_onset_to_onset_min=np.nan,
                interval_prev_offset_to_onset_s=np.nan,
                interval_prev_offset_to_onset_min=np.nan,
            ),
        )
        if subgroup is not None and inter_cell.get("infusion_subgroup") != subgroup:
            continue
        seg_onset = np.asarray(info.get("valid_segments_from_onset_s", np.empty((0, 2))), float).reshape(-1, 2)
        seg_end = np.asarray(info.get("valid_segments_after_end_s", np.empty((0, 2))), float).reshape(-1, 2)
        row = dict(
            path=meta.get("path", ""),
            mouse_id=meta.get("mouse_id", ""),
            recording_date=meta.get("recording_date", ""),
            raw_cell_id=meta.get("raw_cell_id", ""),
            session_id=meta.get("session_id", ""),
            role="followup" if record.get("linked_followup") else "infusion",
            treatment=meta.get("treatment", ""),
            dose_mg_kg=meta.get("dose_mg_kg", ""),
            cell_type=meta.get("cell_type", ""),
            vm_region=meta.get("vm_region", ""),
            trial_id=meta.get("trial_id", ""),
            trial_label=meta.get("trial_label", ""),
            group_included=not bool(reason),
            group_exclusion_reason=reason,
            **inter_cell,
            infusion_duration_s=float(info["infusion_duration_s"]),
            recording_start_from_onset_s=float(info["recording_start_from_onset_s"]),
            recording_end_from_onset_s=float(info["recording_end_from_onset_s"]),
            post_onset_start_s=float(info["post_onset_start_s"]),
            post_onset_end_s=float(info["post_onset_end_s"]),
            post_onset_span_s=float(info["post_onset_span_s"]),
            valid_post_onset_start_s=float(info["valid_post_onset_start_s"]),
            valid_post_onset_end_s=float(info["valid_post_onset_end_s"]),
            valid_post_onset_duration_s=float(info["valid_post_onset_duration_s"]),
            valid_post_onset_duration_min=float(info["valid_post_onset_duration_s"]) / 60.0,
            post_end_start_s=float(info["post_end_start_s"]),
            post_end_end_s=float(info["post_end_end_s"]),
            post_end_span_s=float(info["post_end_span_s"]),
            valid_post_end_start_s=float(info["valid_post_end_start_s"]),
            valid_post_end_end_s=float(info["valid_post_end_end_s"]),
            valid_post_end_duration_s=float(info["valid_post_end_duration_s"]),
            valid_post_end_duration_min=float(info["valid_post_end_duration_s"]) / 60.0,
            valid_segment_count=int(len(seg_onset)),
            valid_segments_from_onset_json=json.dumps([[float(a), float(b)] for a, b in seg_onset]),
        )
        if include_segments:
            row["_cell_key"] = cell_key
            row["_segments_from_onset_s"] = seg_onset
            row["_segments_after_end_s"] = seg_end
        rows.append(row)
    rows.sort(
        key=lambda r: (
            str(r["mouse_id"]),
            str(r["recording_date"]),
            int(r["infusion_order"]) if r["infusion_order"] else 10**9,
            0 if r["role"] == "infusion" else 1,
            str(r["session_id"]),
        )
    )
    return rows


def _interval_row_hover_text(row, metric_key):
    status_suffix = "" if row["group_included"] else " [excluded]"
    if row["previous_cell_id"]:
        prev_trt = f" (prev: {row['previous_treatment']})" if row.get("previous_treatment") else ""
        pair_desc = f"Cell {row['previous_cell_id']} → Cell {row['raw_cell_id']}{prev_trt}"
    else:
        pair_desc = f"Cell {row['raw_cell_id']} (1st infused cell on date)"
    sub_suffix = (
        f" | {row['infusion_subgroup_label']}"
        if row.get("infusion_subgroup") in {"first_drug", "subsequent_drug"} and row.get("infusion_subgroup_label")
        else ""
    )
    onset_min = row["interval_onset_to_onset_min"]
    after_end_min = row["interval_prev_offset_to_onset_min"]
    post_vm_min = row["valid_post_onset_duration_min"]
    if metric_key == "valid_post_onset_duration_min":
        metric_desc = f"Valid post-onset Vm: {post_vm_min:.2f} min ({row['valid_post_onset_duration_s']:.0f} s)"
    elif metric_key == "interval_prev_offset_to_onset_min":
        metric_desc = f"After prev end: {after_end_min:.2f} min ({row['interval_prev_offset_to_onset_s']:.0f} s)"
    else:
        metric_desc = f"Onset-to-onset: {onset_min:.2f} min ({row['interval_onset_to_onset_s']:.0f} s)"
    return format_unit_identity(
        row,
        "cell",
        extra=f"{pair_desc} | {row['treatment']} {row['dose_mg_kg']} mg/kg{sub_suffix}{status_suffix}\n{metric_desc}",
    )


def _interval_group_label(group):
    cell = group["cell_type"] or "All"
    sub = group.get("infusion_subgroup")
    sub_label = group.get("infusion_subgroup_label") or INFUSION_SUBGROUP_LABELS.get(sub, "")
    base = f"{group['region']} | {cell}\n{group['treatment']} {group['dose_mg_kg']} mg/kg"
    if sub in {"first_drug", "subsequent_drug"} and sub_label:
        return f"{base}\n{sub_label}"
    return base


def _interval_group_flat_label(group):
    cell = f" | {group['cell_type']}" if group["cell_type"] else ""
    sub = group.get("infusion_subgroup")
    sub_label = group.get("infusion_subgroup_label") or INFUSION_SUBGROUP_LABELS.get(sub, "")
    base = f"VM | {group['treatment']} {group['dose_mg_kg']} mg/kg | {group['region']}{cell}"
    if sub in {"first_drug", "subsequent_drug"} and sub_label:
        return f"{base} | {sub_label}"
    return base


def build_recording_interval_groups(result, group_index=None, *, subgroup=None, separate_drug_subgroups=True):
    """Group post-infusion interval metrics by Vm -> region -> cell_type -> treatment -> dose -> drug subgroup."""
    rows = recording_interval_rows(result, group_index, include_segments=True, subgroup=subgroup)
    primary_rows = [r for r in rows if r["role"] == "infusion" and r["group_included"]]
    if not primary_rows:
        primary_rows = [r for r in rows if r["group_included"]]

    def _row_subgroup(row):
        if subgroup is not None:
            return subgroup
        if separate_drug_subgroups:
            return row.get("infusion_subgroup") or ("saline" if _is_saline_treatment(row.get("treatment")) else "first_drug")
        return "all"

    buckets = defaultdict(list)
    if group_index is not None:
        group = result["groups"][group_index]
        for row in primary_rows:
            sub = _row_subgroup(row)
            key = (group["region"], group["cell_type"], group["treatment"], str(group["dose_mg_kg"]), group["dose_mg_kg"], sub)
            buckets[key].append(row)
    else:
        for row in primary_rows:
            region = str(row.get("vm_region") or "").strip()
            cell_type = str(row.get("cell_type") or "").strip()
            treatment = str(row.get("treatment") or "").strip()
            dose = row.get("dose_mg_kg", "")
            sub = _row_subgroup(row)
            buckets[(region, cell_type, treatment, str(dose), dose, sub)].append(row)
    grouped = []
    for (region, cell_type, treatment, _, dose, sub), g_rows in sorted(
        buckets.items(),
        key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], INFUSION_SUBGROUP_ORDER.get(kv[0][5], 99), kv[0][5]),
    ):
        metrics = {}
        for metric_key, _ in INTERVAL_GROUP_METRICS:
            valid_rows = [r for r in g_rows if np.isfinite(r[metric_key])]
            values = [float(r[metric_key]) for r in valid_rows]
            unit_ids = [
                tuple(r.get("_cell_key") or (r["mouse_id"], r["recording_date"], r["raw_cell_id"], r["session_id"]))
                for r in valid_rows
            ]
            n = len(values)
            mouse_count = len({r["mouse_id"] for r in valid_rows if r.get("mouse_id")})
            mean = float(np.mean(values)) if n else np.nan
            sem = float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            metrics[metric_key] = dict(
                rows=valid_rows,
                values=values,
                unit_ids=unit_ids,
                n=n,
                mouse_count=mouse_count,
                mean=mean,
                sem=sem,
            )
        grouped.append(
            dict(
                recording_type="Vm",
                region=region,
                cell_type=cell_type,
                treatment=treatment,
                dose_mg_kg=dose,
                infusion_subgroup=sub,
                infusion_subgroup_label=INFUSION_SUBGROUP_LABELS.get(sub, ""),
                rows=g_rows,
                metrics=metrics,
            )
        )
    return grouped


def export_recording_interval_group_tables(result):
    rows = []
    for group in build_recording_interval_groups(result, group_index=None):
        base = dict(
            recording_type=group["recording_type"],
            region=group["region"],
            cell_type=group["cell_type"],
            treatment=group["treatment"],
            dose_mg_kg=group["dose_mg_kg"],
            infusion_subgroup=group["infusion_subgroup"],
            infusion_subgroup_label=group["infusion_subgroup_label"],
        )
        for metric_key, _ in INTERVAL_GROUP_METRICS:
            info = group["metrics"][metric_key]
            rows.append(
                dict(
                    base,
                    metric=metric_key,
                    metric_label=INTERVAL_METRIC_LABELS[metric_key],
                    n=info["n"],
                    mouse_count=info["mouse_count"],
                    mean=info["mean"],
                    sem=info["sem"],
                    values_json=json.dumps([float(v) for v in info["values"]]),
                )
            )
    return rows


def _plot_interval_metric_panel(ax, metric_key, groups_with_colors, *, stats=None):
    xs = np.arange(len(groups_with_colors), dtype=float)
    means = []
    sems = []
    all_n = 0
    all_mice = set()
    x_ticks = []
    seen_legend = set()
    for pos, (group, color, tick_label, legend_prefix) in zip(xs, groups_with_colors):
        info = group["metrics"][metric_key]
        means.append(info["mean"])
        sems.append(info["sem"])
        x_ticks.append(tick_label)
        all_n += info["n"]
        all_mice.update(r["mouse_id"] for r in info["rows"] if r.get("mouse_id"))
        sample_text = format_sample_size(info["n"], "cell", info["mouse_count"])
        mean_val = info["mean"]
        sem_val = info["sem"]
        if np.isfinite(mean_val):
            bar_label = f"{legend_prefix} mean ± SEM ({sample_text})" if legend_prefix else (
                f"Group mean ± SEM ({sample_text})" if "group_bar" not in seen_legend else None
            )
            if not legend_prefix:
                seen_legend.add("group_bar")
            ax.bar(pos, mean_val, width=0.52, color=color, alpha=0.28, edgecolor=color, linewidth=1.2,
                   label=bar_label, zorder=2)
            yerr = sem_val if np.isfinite(sem_val) else 0.0
            ax.errorbar(pos, mean_val, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.4, capsize=5, zorder=3)
        if info["n"]:
            offsets = np.linspace(-0.14, 0.14, info["n"]) if info["n"] > 1 else np.zeros(1)
            dot_x = pos + offsets
            dot_y = np.asarray(info["values"], float)
            dot_label = None
            if not legend_prefix and "group_pts" not in seen_legend:
                seen_legend.add("group_pts")
                dot_label = "Individual cells (hover for ID)"
            sc = ax.scatter(dot_x, dot_y, s=36, facecolor="white", edgecolor=color, linewidth=1.3,
                            label=dot_label, zorder=4)
            scatter_labels = [_interval_row_hover_text(r, metric_key) for r in info["rows"]]
            tag_unit_scatter(sc, scatter_labels, individual=True, default_visible=True)
    if not seen_legend and not any(prefix for _, _, _, prefix in groups_with_colors):
        summary_sample = format_sample_size(all_n, "cell", len(all_mice))
        ax.plot([], [], "s", color="#1766a1", alpha=0.4, label=f"Group mean ± SEM ({summary_sample})")
    ax.set_xticks(xs)
    ax.set_xticklabels(x_ticks, fontsize=8.5)
    ax.set_ylabel(INTERVAL_METRIC_LABELS[metric_key])
    if stats is not None:
        ax.set_title(f"{INTERVAL_METRIC_LABELS[metric_key]}\n{_format_nonparametric_stat_text(stats)}", fontsize=10)
    else:
        summary_sample = format_sample_size(all_n, "cell", len(all_mice))
        ax.set_title(f"{INTERVAL_METRIC_LABELS[metric_key]} ({summary_sample})", fontsize=10)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize="x-small", loc="best")


def recording_intervals_figure(result, choice):
    group_index = choice.get("index")
    groups = build_recording_interval_groups(result, group_index=group_index, subgroup=choice.get("subgroup"))
    if not groups:
        fig = Figure(figsize=(10, 4.5), constrained_layout=True)
        ax = fig.subplots()
        ax.axis("off")
        ax.text(.5, .5, "No whole-cell infusion recordings available for this selection.",
                ha="center", va="center", transform=ax.transAxes)
        return fig
    active_metrics = [
        metric_key for metric_key, _ in INTERVAL_GROUP_METRICS
        if any(g["metrics"][metric_key]["n"] > 0 for g in groups)
    ]
    if not active_metrics:
        active_metrics = ["valid_post_onset_duration_min"]
    palette = ["#1766a1", "#c45b20", "#2a9d8f", "#7b2cbf", "#d95f02", "#3b7a57"]
    groups_with_colors = [
        (g, palette[i % len(palette)], _interval_group_label(g), "")
        for i, g in enumerate(groups)
    ]
    width = max(8.5, 2.4 * len(groups) + 2.5)
    height = max(4.8, 3.3 * len(active_metrics))
    fig = Figure(figsize=(width, height), constrained_layout=True)
    axes = np.atleast_1d(fig.subplots(len(active_metrics), 1, sharex=True))
    for ax, metric_key in zip(axes, active_metrics):
        _plot_interval_metric_panel(ax, metric_key, groups_with_colors)
    axes[-1].set_xlabel("Categorization (Region | Cell type | Treatment & Dose)")
    fig.suptitle(choice["title"])
    return fig


def recording_intervals_compare_figure(result, first, second):
    idx_a, idx_b = first.get("index"), second.get("index")
    sub_a, sub_b = first.get("subgroup"), second.get("subgroup")
    if idx_a is None or idx_b is None:
        raise ValueError("Select two specific whole-cell groups to compare")
    if idx_a == idx_b and sub_a == sub_b:
        raise ValueError("Choose two different whole-cell groups to compare")
    groups_a = build_recording_interval_groups(
        result, group_index=idx_a, subgroup=sub_a, separate_drug_subgroups=sub_a is not None
    )
    groups_b = build_recording_interval_groups(
        result, group_index=idx_b, subgroup=sub_b, separate_drug_subgroups=sub_b is not None
    )
    if not groups_a or not groups_b:
        fig = Figure(figsize=(10, 4.5), constrained_layout=True)
        ax = fig.subplots()
        ax.axis("off")
        ax.text(.5, .5, "Insufficient whole-cell interval recordings for one or both groups.",
                ha="center", va="center", transform=ax.transAxes)
        return fig
    ga, gb = groups_a[0], groups_b[0]
    active_metrics = [
        metric_key for metric_key, _ in INTERVAL_GROUP_METRICS
        if ga["metrics"][metric_key]["n"] > 0 or gb["metrics"][metric_key]["n"] > 0
    ]
    if not active_metrics:
        active_metrics = ["valid_post_onset_duration_min"]
    fig = Figure(figsize=(9.5, max(5.0, 3.4 * len(active_metrics))), constrained_layout=True)
    axes = np.atleast_1d(fig.subplots(len(active_metrics), 1, sharex=True))
    label_a, label_b = _interval_group_flat_label(ga), _interval_group_flat_label(gb)
    pair_spec = [
        (ga, "#1766a1", _interval_group_label(ga), label_a),
        (gb, "#c45b20", _interval_group_label(gb), label_b),
    ]
    for ax, metric_key in zip(axes, active_metrics):
        ia, ib = ga["metrics"][metric_key], gb["metrics"][metric_key]
        stats = nonparametric_two_group_stats(
            ia["values"], ia["unit_ids"], ib["values"], ib["unit_ids"],
            unit_type="cell", allow_paired=False,
        )
        _plot_interval_metric_panel(ax, metric_key, pair_spec, stats=stats)
    axes[-1].set_xlabel("Compared whole-cell groups")
    fig.suptitle("Post-infusion recording interval comparison")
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
        n_u, n_m = series_sample_counts(data["units"], lambda u: u["metrics"][field]["values"])
        sample_text = format_sample_size(n_u, group["unit_type"], n_m)
        for unit in data["units"]:
            u_line, = ax.plot(time, unit["metrics"][field]["values"], color=".7", linewidth=.8, alpha=.6)
            tag_unit_line(u_line, format_unit_identity(unit, group["unit_type"]),
                          individual=True, default_visible=True)
        label = f"Group mean ± SEM ({sample_text})" if np.any(count > 1) else f"Group mean ({sample_text})"
    else:
        label = "Recording"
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
    time_range = _active_time_range(result, "intervals")
    if time_range is not None:
        pairs = [(time, mean)]
        if sem is not None:
            pairs.extend([(time, mean - sem), (time, mean + sem)])
        _apply_time_range_to_axes([ax], time_range, pairs)
    ax.legend(fontsize="small")
    ax.set_xlabel("Seconds from first measured infusion onset")
    return fig


def power_series_figure(result, choice):
    individual = choice["kind"] == "individual_power_series"
    if individual:
        record = result["records"][choice["index"]]
        data = record["signals"][choice["signal"]]["power_series"]
        mean, sem = data["power"], None
        mean_label = "Recording"
    else:
        group = result["groups"][choice["index"]]
        data = group["power_series"]
        mean, sem = data["mean"], data["sem"]
        n_u, n_m = series_sample_counts(data["units"], lambda u: u["values"])
        sample_text = format_sample_size(n_u, group["unit_type"], n_m)
        has_sem = sem is not None and np.isfinite(sem).any()
        mean_label = f"Group mean ± SEM ({sample_text})" if has_sem else f"Group mean ({sample_text})"
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    ax = fig.subplots()
    if not individual:
        for unit in data["units"]:
            unit_line, = ax.plot(data["time_s"], unit["values"], color=".7", linewidth=.8, alpha=.6)
            unit_line.get_path().should_simplify = False
            tag_unit_line(unit_line, format_unit_identity(unit, group["unit_type"]),
                          individual=True, default_visible=True)
    line, = ax.plot(data["time_s"], mean, color="black", label=mean_label)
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
    time_range = _active_time_range(result, "power")
    if time_range is not None:
        pairs = [(data["time_s"], mean)]
        if sem is not None:
            pairs.extend([(data["time_s"], mean - sem), (data["time_s"], mean + sem)])
        _apply_time_range_to_axes([ax], time_range, pairs)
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
    u_type = data.get("unit_type", "cell" if signal == "vm" else "trial")
    for period, color in (("pre", "black"), ("post", "red")):
        values = data[period+"_psd"]
        if group:
            n_arr = np.asarray(data.get(period+"_psd_n", []), dtype=int)
            m_arr = np.asarray(data.get(period+"_psd_mice", []), dtype=int)
            n_u = int(np.max(n_arr)) if len(n_arr) else 0
            n_m = int(np.max(m_arr)) if len(m_arr) else 0
            sample_text = format_sample_size(n_u, u_type, n_m)
            lbl = f"{period.upper()} mean ± SEM ({sample_text})" if n_u > 1 else f"{period.upper()} mean ({sample_text})"
        else:
            lbl = period.upper()
        ax.plot(data["frequency_hz"], values, color=color, zorder=3, label=lbl)
        sem = data.get(period+"_psd_sem") if group else None
        if sem is not None and np.isfinite(sem).any():
            ax.fill_between(data["frequency_hz"], values-sem, values+sem, color=color, alpha=.18, zorder=2)
        if not group and not np.isfinite(values).any():
            ax.text(.02, .02 if period == "pre" else .08,
                period.upper()+": "+(data.get(period+"_spectral_reason") or "Unavailable"),
                transform=ax.transAxes, fontsize="small")
    if group:
        for period, color in (("pre", "0.45"), ("post", "#d95f5f")):
            for unit in data.get("units", ()):
                u_psd = np.asarray(unit.get(period+"_psd", []), dtype=float)
                if u_psd.size and np.isfinite(u_psd).any():
                    u_line, = ax.plot(data["frequency_hz"], u_psd, color=color, linewidth=.75, alpha=.35, zorder=1.5)
                    tag_unit_line(u_line, format_unit_identity(unit, u_type, extra=f"Period: {period.upper()} PSD"),
                                  individual=True, default_visible=False)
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
        label = f"Recording #{choice['index'] + 1} ({record['metadata']['treatment']} {record['metadata']['dose_mg_kg']} mg/kg)"
        u_type = "trial" if signal == "lfp" else "cell"
        sample_text = "n = 1 recording"
        hover_label = format_unit_identity(record["metadata"], u_type)
    else:
        group = result["groups"][choice["index"]]
        if group["signal"] != signal:
            raise ValueError("Moving choice signal does not match its group")
        data = group["moving"]
        summary = data["metrics"][field]
        mean, sem, count = summary["mean"], summary["sem"], summary["contributing_units"]
        label = group_title(group)
        u_type = group["unit_type"]
        n_u, n_m = series_sample_counts(data["units"], lambda u: u["metrics"][field]["values"])
        sample_text = format_sample_size(n_u, u_type, n_m)
        hover_label = None
    return dict(individual=individual, signal=signal, metric=metric, field=field, data=data,
                time=data["time_s"], mean=mean, sem=sem, count=count, label=label,
                unit_type=u_type, sample_text=sample_text, hover_label=hover_label)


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
            u_line, = ax.plot(series["time"], unit["metrics"][series["metric"]+"_delta"]["values"],
                              color=".7", linewidth=.8, alpha=.6)
            tag_unit_line(u_line, format_unit_identity(unit, series["unit_type"]),
                          individual=True, default_visible=True)
        has_sem = series["sem"] is not None and np.isfinite(series["sem"]).any()
        mean_lbl = f"Group mean ± SEM ({series['sample_text']})" if has_sem else f"Group mean ({series['sample_text']})"
    else:
        mean_lbl = "Recording"
    ax.plot(series["time"], series["mean"], color="black", label=mean_lbl)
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
    time_range = _active_time_range(result, "vm")
    if time_range is not None:
        pairs = [(series["time"], series["mean"])]
        if series["sem"] is not None:
            pairs.extend([
                (series["time"], series["mean"] - series["sem"]),
                (series["time"], series["mean"] + series["sem"]),
            ])
        _apply_time_range_to_axes([ax], time_range, pairs)
    ax.legend(fontsize="small")
    return fig


def moving_compare_figure(result, first, second, length_mode=None):
    left, right = moving_series(result, first), moving_series(result, second)
    if (left["signal"], left["metric"]) != (right["signal"], right["metric"]):
        raise ValueError("Comparison curves must have the same signal and metric")
    if _same_compare_curve(first, second):
        raise ValueError("Choose two different moving curves")
    left, mask_a, right, mask_b, stats, binned, time_range, mode, cutoff_end_s = _prepare_compare_series_and_stats(
        result, first, left, second, right, "moving", length_mode=length_mode
    )
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    [ax], [p_ax], _ = _build_compare_pvalue_grid(fig, n_cols=1)
    mean_sem_pairs = []
    for series, color in ((left, "#1766a1"), (right, "#c45b20")):
        curve_line, = ax.plot(series["time"], series["mean"], color=color, linewidth=1.6, zorder=3,
                              label=f"{series['label']} ({series['sample_text']})")
        mean_sem_pairs.append((series["time"], series["mean"]))
        if series["individual"] and series.get("hover_label"):
            tag_unit_line(curve_line, series["hover_label"], individual=False, default_visible=True)
        if series["sem"] is not None:
            ax.fill_between(series["time"], series["mean"]-series["sem"],
                            series["mean"]+series["sem"], color=color, alpha=.15, zorder=2)
            mean_sem_pairs.extend([
                (series["time"], series["mean"] - series["sem"]),
                (series["time"], series["mean"] + series["sem"]),
            ])
    for series, mask, color in ((left, mask_a, "#1766a1"), (right, mask_b, "#c45b20")):
        if not series["individual"]:
            for unit in series["data"].get("units", ()):
                u_vals = np.asarray(unit["metrics"][series["field"]]["values"], dtype=float)[mask]
                if u_vals.size and np.isfinite(u_vals).any():
                    u_line, = ax.plot(series["time"], u_vals, color=color, linewidth=.75, alpha=.32, zorder=1.5)
                    tag_unit_line(u_line, format_unit_identity(unit, series["unit_type"], extra=series["label"]),
                                  individual=True, default_visible=False)
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
    draw_pvalue_strip(p_ax, binned["edges"], binned["p_values"], zero_line=True, zero_color=".5")
    length_suffix = (
        f" (matched ≤ {cutoff_end_s:g} s)" if cutoff_end_s is not None
        else " (matched: no post-onset data)"
    ) if mode == "shortest" else ""
    ax.set(ylabel=moving_ylabel(left),
           title=f"Moving {left['metric'].replace('_', ' ')} comparison{length_suffix} | {_format_nonparametric_stat_text(stats)}")
    p_ax.set_xlabel("Seconds from first measured infusion onset")
    _apply_time_range_to_axes([ax], time_range, mean_sem_pairs)
    ax.legend(fontsize="small")
    return fig


def paired_metric_compare_figure(result, first, second):
    group_a = result["groups"][first["index"]]
    group_b = result["groups"][second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different groups to compare")
    metric = "comparison_power" if first["kind"] == "power" else first["kind"]
    other_metric = "comparison_power" if second["kind"] == "power" else second["kind"]
    if metric != other_metric or group_a["signal"] != group_b["signal"]:
        raise ValueError("Compared groups must have the same signal and metric")
    unit = "mV" if group_a["signal"] == "vm" else "µV"
    if metric == "comparison_power":
        unit += "²"
    def _extract(group):
        rows = []
        for item in group.get("units", ()):
            pair = np.asarray(item.get(metric + "_pair", [np.nan, np.nan]), float)
            if len(pair) == 2 and np.isfinite(pair).all():
                rows.append((tuple(item["unit"]), item, float(pair[0]), float(pair[1]), float(pair[1] - pair[0])))
        return rows
    rows_a, rows_b = _extract(group_a), _extract(group_b)
    pre_stats = nonparametric_two_group_stats(
        [r[2] for r in rows_a], [r[0] for r in rows_a],
        [r[2] for r in rows_b], [r[0] for r in rows_b], unit_type=group_a["unit_type"],
    )
    post_stats = nonparametric_two_group_stats(
        [r[3] for r in rows_a], [r[0] for r in rows_a],
        [r[3] for r in rows_b], [r[0] for r in rows_b], unit_type=group_a["unit_type"],
    )
    delta_stats = nonparametric_two_group_stats(
        [r[4] for r in rows_a], [r[0] for r in rows_a],
        [r[4] for r in rows_b], [r[0] for r in rows_b], unit_type=group_a["unit_type"],
    )
    fig = Figure(figsize=(11.5, 6), constrained_layout=True)
    ax, delta_ax = fig.subplots(1, 2)
    labels = group_a.get("period_labels", ["PRE", "POST"])
    colors = ("#1766a1", "#c45b20")
    x_offsets = (-0.12, 0.12)
    for pos_idx, (group, rows, color, offset) in enumerate(((group_a, rows_a, colors[0], x_offsets[0]),
                                                            (group_b, rows_b, colors[1], x_offsets[1]))):
        mouse_count = len({r[1]["mouse_id"] for r in rows if r[1].get("mouse_id")})
        sample_text = format_sample_size(len(rows), group["unit_type"], mouse_count)
        grp_lbl = f"{group_title(group)} ({sample_text})"
        for _, item, pre_v, post_v, d_v in rows:
            line, = ax.plot([0 + offset, 1 + offset], [pre_v, post_v], "o-", color=color, linewidth=.75, alpha=.35, markersize=3.5)
            extra = f"{labels[0]}: {pre_v:.4g} {unit}, {labels[1]}: {post_v:.4g} {unit} (Δ = {d_v:+.4g} {unit})"
            tag_unit_line(line, format_unit_identity(item, group["unit_type"], extra=extra),
                          individual=True, default_visible=True)
        if rows:
            pre_vals = np.asarray([r[2] for r in rows], float)
            post_vals = np.asarray([r[3] for r in rows], float)
            d_vals = np.asarray([r[4] for r in rows], float)
            means = [float(np.mean(pre_vals)), float(np.mean(post_vals))]
            sems = [float(np.std(pre_vals, ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else 0.0,
                    float(np.std(post_vals, ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else 0.0]
            ax.errorbar([0 + offset, 1 + offset], means, yerr=sems if len(rows) > 1 else None,
                        fmt="o-", color=color, linewidth=2, capsize=4, label=grp_lbl, zorder=4)
            jitter = np.linspace(-0.12, 0.12, len(rows)) if len(rows) > 1 else np.zeros(1)
            sc = delta_ax.scatter(pos_idx + jitter, d_vals, s=34, facecolor="white", edgecolor=color, linewidth=1.2, zorder=3)
            sc_labels = [format_unit_identity(item, group["unit_type"], extra=f"Δ: {d_v:+.4g} {unit}")
                         for _, item, _, _, d_v in rows]
            tag_unit_scatter(sc, sc_labels, individual=True, default_visible=True)
            d_mean = float(np.mean(d_vals))
            d_sem = float(np.std(d_vals, ddof=1) / np.sqrt(len(rows))) if len(rows) > 1 else 0.0
            delta_ax.errorbar([pos_idx], [d_mean], yerr=[d_sem] if len(rows) > 1 else None,
                              fmt="o", color=color, markersize=7, capsize=5, label=grp_lbl, zorder=4)
        else:
            ax.plot([], [], "o-", color=color, label=grp_lbl)
            delta_ax.plot([], [], "o", color=color, label=grp_lbl)
    band_label = f"{group_a.get('comparison_power_low_hz', 1):g}–{group_a.get('comparison_power_high_hz', 4):g} Hz power"
    metric_label = dict(mean="Subthreshold Vm", comparison_power=band_label,
                        sd="Within-window SD (ddof=0)").get(metric, metric)
    pre_p = f"p={pre_stats['p_value']:.3g}" if np.isfinite(pre_stats["p_value"]) else pre_stats["test_status"]
    post_p = f"p={post_stats['p_value']:.3g}" if np.isfinite(post_stats["p_value"]) else post_stats["test_status"]
    ax.set(xticks=[0, 1], xticklabels=labels, ylabel=f"{metric_label} ({unit})",
           title=f"PRE/POST comparison\nPRE {pre_p} | POST {post_p}")
    ax.legend(fontsize="x-small")
    delta_ax.axhline(0, color="0.5", linestyle="--", linewidth=.7)
    delta_ax.set(xticks=[0, 1], xticklabels=["Group 1", "Group 2"],
                 ylabel=f"Δ {labels[1]} − {labels[0]} ({unit})",
                 title=f"Change comparison\n{_format_nonparametric_stat_text(delta_stats)}")
    delta_ax.legend(fontsize="x-small")
    fig.suptitle(f"{metric_label} | Two-group comparison")
    return fig


def psd_compare_figure(result, first, second):
    group_a, group_b = result["groups"][first["index"]], result["groups"][second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different groups to compare")
    if group_a["signal"] != group_b["signal"]:
        raise ValueError("Compared PSD groups must have the same signal")
    signal = group_a["signal"]
    units = "mV²/Hz" if signal == "vm" else "µV²/Hz"
    stat_bin_hz = _active_stat_bin(result, "psd")
    fig = Figure(figsize=(12.6, 5.8), constrained_layout=True)
    [ax_post, ax_delta], [p_post, p_delta], _ = _build_compare_pvalue_grid(fig, n_cols=2, sharex_cols=True, sharey_cols=False)
    freq_a = np.asarray(group_a["frequency_hz"], float)
    freq_b = np.asarray(group_b["frequency_hz"], float)
    def _extract_psd(group):
        unit_ids, post_mat, delta_mat, unit_objs = [], [], [], []
        for u in group.get("units", ()):
            p_post_u = np.asarray(u.get("post_psd", []), float)
            p_pre_u = np.asarray(u.get("pre_psd", []), float)
            if p_post_u.size and np.isfinite(p_post_u).any():
                unit_ids.append(tuple(u["unit"]))
                post_mat.append(p_post_u)
                delta_mat.append(p_post_u - p_pre_u if p_pre_u.shape == p_post_u.shape else np.full_like(p_post_u, np.nan))
                unit_objs.append(u)
        return unit_ids, np.asarray(post_mat, float), np.asarray(delta_mat, float), unit_objs
    ids_a, post_a, delta_a, objs_a = _extract_psd(group_a)
    ids_b, post_b, delta_b, objs_b = _extract_psd(group_b)
    anchor_hz = float(min(freq_a[0], freq_b[0])) if (len(freq_a) and len(freq_b)) else 0.0
    binned_post = _binned_compare_stats_core(
        freq_a, ids_a, post_a, freq_b, ids_b, post_b, stat_bin_hz,
        unit_type=group_a["unit_type"], anchor=anchor_hz,
    )
    binned_delta = _binned_compare_stats_core(
        freq_a, ids_a, delta_a, freq_b, ids_b, delta_b, stat_bin_hz,
        unit_type=group_a["unit_type"], anchor=anchor_hz,
    )
    post_stats = series_two_group_stats(freq_a, ids_a, post_a, freq_b, ids_b, post_b,
                                        unit_type=group_a["unit_type"],
                                        window_bounds=(float(freq_a[0]), float(freq_a[-1])))
    post_stats["pointwise_times"] = binned_post["centers"]
    post_stats["pointwise_p_values"] = binned_post["p_values"]
    post_stats["pointwise_tested"] = binned_post["n_valid"]
    post_stats["pointwise_sig_count"] = binned_post["n_sig_05"]
    delta_stats = series_two_group_stats(freq_a, ids_a, delta_a, freq_b, ids_b, delta_b,
                                         unit_type=group_a["unit_type"],
                                         window_bounds=(float(freq_a[0]), float(freq_a[-1])))
    delta_stats["pointwise_times"] = binned_delta["centers"]
    delta_stats["pointwise_p_values"] = binned_delta["p_values"]
    delta_stats["pointwise_tested"] = binned_delta["n_valid"]
    delta_stats["pointwise_sig_count"] = binned_delta["n_sig_05"]
    for group, freq, post_mat, delta_mat, objs, color in (
        (group_a, freq_a, post_a, delta_a, objs_a, "#1766a1"),
        (group_b, freq_b, post_b, delta_b, objs_b, "#c45b20"),
    ):
        for ax, mat, label_suffix in ((ax_post, post_mat, "POST PSD"), (ax_delta, delta_mat, "ΔPSD (POST−PRE)")):
            valid_rows = [row for row in mat if np.isfinite(row).any()]
            n_u = len(valid_rows)
            n_m = len({u["mouse_id"] for u, row in zip(objs, mat) if np.isfinite(row).any()})
            sample_text = format_sample_size(n_u, group["unit_type"], n_m)
            if n_u:
                arr = np.asarray(valid_rows, float)
                mean = np.nanmean(arr, axis=0)
                sem = np.nanstd(arr, axis=0, ddof=1) / np.sqrt(np.maximum(1, np.isfinite(arr).sum(axis=0))) if n_u > 1 else None
                ax.plot(freq, mean, color=color, linewidth=1.6, zorder=3, label=f"{group_title(group)} ({sample_text})")
                if sem is not None and np.isfinite(sem).any():
                    ax.fill_between(freq, mean - sem, mean + sem, color=color, alpha=.18, zorder=2)
                for u, row in zip(objs, mat):
                    if np.isfinite(row).any():
                        u_line, = ax.plot(freq, row, color=color, linewidth=.7, alpha=.32, zorder=1.5)
                        tag_unit_line(u_line, format_unit_identity(u, group["unit_type"], extra=label_suffix),
                                      individual=True, default_visible=False)
            else:
                ax.plot([], [], color=color, label=f"{group_title(group)} ({sample_text})")
    ax_post.axhline(0, color=".5", linestyle=":")
    ax_delta.axhline(0, color=".5", linestyle=":")
    draw_pvalue_strip(p_post, binned_post["edges"], binned_post["p_values"], zero_line=False)
    draw_pvalue_strip(p_delta, binned_delta["edges"], binned_delta["p_values"], zero_line=False)
    p_delta.set_ylabel("")
    ax_post.set(ylabel=f"POST PSD ({units})",
                xlim=(min(freq_a[0], freq_b[0]), max(freq_a[-1], freq_b[-1])),
                title=f"POST PSD comparison\n{_format_nonparametric_stat_text(post_stats)}")
    ax_delta.set(ylabel=f"ΔPSD POST − PRE ({units})",
                 title=f"ΔPSD (POST − PRE) comparison\n{_format_nonparametric_stat_text(delta_stats)}")
    p_post.set_xlabel("Frequency (Hz)")
    p_delta.set_xlabel("Frequency (Hz)")
    ax_post.legend(fontsize="x-small")
    ax_delta.legend(fontsize="x-small")
    fig.suptitle(f"{signal.upper()} PSD two-group comparison")
    return fig


def power_series_compare_figure(result, first, second):
    group_a, group_b = result["groups"][first["index"]], result["groups"][second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different groups to compare")
    if group_a["signal"] != group_b["signal"]:
        raise ValueError("Compared power series groups must have the same signal")
    da, db = group_a["power_series"], group_b["power_series"]
    time_range = _active_time_range(result, "power")
    stat_bin_s = _active_stat_bin(result, "power_series")
    fig = Figure(figsize=(11.4, 6.8), constrained_layout=True)
    [ax], [p_ax], _ = _build_compare_pvalue_grid(fig, n_cols=1)
    mean_sem_pairs = []
    for group, data, color in ((group_a, da, "#1766a1"), (group_b, db, "#c45b20")):
        n_u, n_m = series_sample_counts(data["units"], lambda u: u["values"])
        sample_text = format_sample_size(n_u, group["unit_type"], n_m)
        ax.plot(data["time_s"], data["mean"], color=color, linewidth=1.6, zorder=3,
                label=f"{group_title(group)} ({sample_text})")
        mean_sem_pairs.append((data["time_s"], data["mean"]))
        sem = data.get("sem")
        if sem is not None and np.isfinite(sem).any():
            ax.fill_between(data["time_s"], data["mean"] - sem, data["mean"] + sem, color=color, alpha=.18, zorder=2)
            mean_sem_pairs.extend([
                (data["time_s"], np.asarray(data["mean"], float) - np.asarray(sem, float)),
                (data["time_s"], np.asarray(data["mean"], float) + np.asarray(sem, float)),
            ])
        for u in data["units"]:
            u_vals = np.asarray(u["values"], float)
            if u_vals.size and np.isfinite(u_vals).any():
                u_line, = ax.plot(data["time_s"], u_vals, color=color, linewidth=.75, alpha=.32, zorder=1.5)
                tag_unit_line(u_line, format_unit_identity(u, group["unit_type"]), individual=True, default_visible=False)
    ids_a = [tuple(u["unit"]) for u in da["units"]]
    mat_a = np.asarray([u["values"] for u in da["units"]], float) if da["units"] else np.zeros((0, len(da["time_s"])))
    ids_b = [tuple(u["unit"]) for u in db["units"]]
    mat_b = np.asarray([u["values"] for u in db["units"]], float) if db["units"] else np.zeros((0, len(db["time_s"])))
    binned = _binned_compare_stats_core(
        da["time_s"], ids_a, mat_a, db["time_s"], ids_b, mat_b, stat_bin_s,
        unit_type=group_a["unit_type"], anchor=0.0, x_range=time_range,
    )
    stats = series_two_group_stats(da["time_s"], ids_a, mat_a, db["time_s"], ids_b, mat_b,
                                   unit_type=group_a["unit_type"], window_bounds=time_range)
    stats["pointwise_times"] = binned["centers"]
    stats["pointwise_p_values"] = binned["p_values"]
    stats["pointwise_tested"] = binned["n_valid"]
    stats["pointwise_sig_count"] = binned["n_sig_05"]
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    draw_pvalue_strip(p_ax, binned["edges"], binned["p_values"], zero_line=True, zero_color=".5")
    source_label = ("AP-removed Vm" if group_a["signal"] == "vm" and da.get("ap_removal_applied")
                    else "recorded-signal")
    ax.set(ylabel=f"{da['power_low_hz']:g}–{da['power_high_hz']:g} Hz power ({da['power_units']})",
           title=f"Unsmoothed {source_label} power comparison | {_format_nonparametric_stat_text(stats)}")
    p_ax.set_xlabel("Seconds from first measured infusion onset")
    _apply_time_range_to_axes([ax], time_range, mean_sem_pairs)
    ax.legend(fontsize="small")
    return fig


def heatmap_compare_figure(result, first, second):
    group_a, group_b = result["groups"][first["index"]], result["groups"][second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different groups to compare")
    if group_a["signal"] != group_b["signal"]:
        raise ValueError("Compared heatmaps must have the same signal")
    signal = group_a["signal"]
    display = heatmap_settings(result, signal)
    units = "mV²/Hz" if signal == "vm" else "µV²/Hz"
    hm_a = group_heatmap(result, group_a, display)
    hm_b = group_heatmap(result, group_b, display)
    fig = Figure(figsize=(11, 8.5), constrained_layout=True)
    axes = fig.subplots(2, 1, sharex=True)
    vals = []
    for hm in (hm_a, hm_b):
        valid = np.isfinite(hm["psd"]) & (hm["psd"] >= 0)
        if valid.any():
            vals.append(hm["psd"][valid])
    if display.auto_color:
        high = max((float(np.max(v)) for v in vals), default=1e-12)
        low = 0.0
    else:
        low, high = display.color_min, display.color_max
    norm = Normalize(vmin=low, vmax=max(high, low + 1e-12))
    for ax, group, hm in zip(axes, (group_a, group_b), (hm_a, hm_b)):
        sample_text = format_sample_size(len(group["units"]), group["unit_type"], group["mouse_count"])
        psd = hm["psd"]
        valid = np.isfinite(psd) & (psd >= 0)
        times = hm["time_s"]
        if len(times) and valid.any():
            if "frequency_edges_hz" in hm:
                time_edges = np.r_[times - hm["step_s"] / 2, times[-1] + hm["step_s"] / 2]
                mesh = ax.pcolormesh(time_edges, hm["frequency_edges_hz"], np.ma.masked_where(~valid, psd),
                                     shading="flat", cmap="viridis", norm=norm, rasterized=True)
            else:
                mesh = ax.pcolormesh(times, hm["frequency_hz"], np.ma.masked_where(~valid, psd),
                                     shading="nearest", cmap="viridis", norm=norm, rasterized=True)
            fig.colorbar(mesh, ax=ax, label=f"PSD ({units})")
        else:
            ax.text(.5, .5, "No valid PSD in displayed range", ha="center", transform=ax.transAxes)
        ax.axvline(0, color="white", linestyle="--", linewidth=.7)
        edges = hm.get("frequency_edges_hz", hm["frequency_hz"])
        ax.set(ylabel="Frequency (Hz)", ylim=(edges[0], edges[-1]),
               title=f"{group_title(group)} ({sample_text})")
        if not display.full_range:
            ax.set_xlim(display.start_s, display.end_s)
    axes[-1].set_xlabel("Seconds from first measured infusion onset")
    fig.suptitle(f"{signal.upper()} Group Heatmap Comparison")
    return fig


def movement_bins_compare_figure(result, first, second):
    groups = result.get("movement_bin_groups", [])
    group_a, group_b = groups[first["index"]], groups[second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different movement rate groups to compare")
    if group_a["movement_type"] != group_b["movement_type"]:
        raise ValueError("Compared movement interval groups must share the same movement type")
    time_range = _active_time_range(result, "movement_rates")
    stat_bin_s = _active_stat_bin(result, "movement_bins")
    fig = Figure(figsize=(11.4, 6.4), constrained_layout=True)
    [ax], [p_ax], _ = _build_compare_pvalue_grid(fig, n_cols=1)
    mean_sem_arrays = []
    mean_sem_pairs = []
    for group, color in ((group_a, "#1766a1"), (group_b, "#c45b20")):
        n_u, _ = series_sample_counts(group["units"], lambda u: u["rate_hz"])
        sample_text = format_sample_size(n_u, "mouse")
        lbl = f"{group['treatment']} {group['dose_mg_kg']} mg/kg mean ± SEM ({sample_text})"
        for u in group["units"]:
            u_vals = np.asarray(u["rate_hz"], float)
            if u_vals.size and np.isfinite(u_vals).any():
                u_line, = ax.plot(group["time_s"], u_vals, color=color, linewidth=.75, alpha=.35, zorder=1.5)
                tag_unit_line(u_line, format_unit_identity(u["mouse_id"], "mouse", extra=lbl),
                              individual=True, default_visible=False)
        mean = np.asarray(group["mean"], float)
        sem = group.get("sem")
        ax.plot(group["time_s"], mean, "o-", color=color, markersize=3, linewidth=1.6, zorder=3, label=lbl)
        mean_sem_arrays.append(mean)
        mean_sem_pairs.append((group["time_s"], mean))
        if sem is not None and np.isfinite(sem).any():
            sem_arr = np.asarray(sem, float)
            sem_clean = np.where(np.isfinite(sem_arr), sem_arr, 0.0)
            ax.fill_between(group["time_s"], mean - sem_arr, mean + sem_arr, color=color, alpha=.18, zorder=2)
            mean_sem_arrays.extend([mean - sem_clean, mean + sem_clean])
            mean_sem_pairs.extend([
                (group["time_s"], mean - sem_clean),
                (group["time_s"], mean + sem_clean),
            ])
    ids_a = [u["mouse_id"] for u in group_a["units"]]
    mat_a = np.asarray([u["rate_hz"] for u in group_a["units"]], float) if group_a["units"] else np.zeros((0, len(group_a["time_s"])))
    ids_b = [u["mouse_id"] for u in group_b["units"]]
    mat_b = np.asarray([u["rate_hz"] for u in group_b["units"]], float) if group_b["units"] else np.zeros((0, len(group_b["time_s"])))
    binned = _binned_compare_stats_core(
        group_a["time_s"], ids_a, mat_a, group_b["time_s"], ids_b, mat_b, stat_bin_s,
        unit_type="mouse", anchor=0.0, x_range=time_range,
    )
    stats = series_two_group_stats(group_a["time_s"], ids_a, mat_a, group_b["time_s"], ids_b, mat_b,
                                   unit_type="mouse", window_bounds=time_range)
    stats["pointwise_times"] = binned["centers"]
    stats["pointwise_p_values"] = binned["p_values"]
    stats["pointwise_tested"] = binned["n_valid"]
    stats["pointwise_sig_count"] = binned["n_sig_05"]
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    draw_pvalue_strip(p_ax, binned["edges"], binned["p_values"], zero_line=True, zero_color=".5")
    if time_range is not None:
        _apply_time_range_to_axes([ax], time_range, mean_sem_pairs, nonneg=True)
    else:
        _set_mean_sem_ylim([ax], mean_sem_arrays, nonneg=True)
    ax.set(ylabel="Events / valid camera second (Hz)",
           title=f"{group_a['movement_type'].replace('_', ' ').title()} interval rate comparison | {_format_nonparametric_stat_text(stats)}")
    p_ax.set_xlabel("Seconds from first measured infusion onset")
    ax.legend(fontsize="small")
    return fig


def movement_rate_compare_figure(result, first, second):
    groups = result.get("movement_groups", [])
    group_a, group_b = groups[first["index"]], groups[second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different movement rate groups to compare")
    if group_a["signal"] != "rate" or group_b["signal"] != "rate" or group_a["movement_type"] != group_b["movement_type"]:
        raise ValueError("Compared movement rate groups must share the same movement type")
    base_a, base_b = group_movement_periods(group_a), group_movement_periods(group_b)
    if base_a != base_b:
        raise ValueError("Compared movement rate groups must use the same POST period mode")
    has_followup = bool(group_a.get("followup") or group_b.get("followup"))
    periods = (*base_a, "followup") if has_followup else base_a
    labels = movement_period_labels(result.get("movement_group_parameters") or group_a.get("period_parameters"))
    def _extract(group):
        rows = []
        for u in group.get("units", ()):
            vals = {p: float(u.get(p, np.nan)) for p in periods}
            if any(np.isfinite(v) for v in vals.values()):
                rows.append((u["mouse_id"], u, vals))
        return rows
    rows_a, rows_b = _extract(group_a), _extract(group_b)
    period_stats = {
        p: nonparametric_two_group_stats(
            [r[2][p] for r in rows_a], [r[0] for r in rows_a],
            [r[2][p] for r in rows_b], [r[0] for r in rows_b],
            unit_type="mouse",
        )
        for p in periods
    }
    fig = Figure(figsize=(9.5, 6), constrained_layout=True)
    ax = fig.subplots()
    mean_sem_arrays = []
    for group, rows, color, offset in ((group_a, rows_a, "#1766a1", -0.12),
                                       (group_b, rows_b, "#c45b20", 0.12)):
        n_valid = len(rows)
        sample_text = format_sample_size(n_valid, "mouse")
        grp_lbl = f"{group['treatment']} {group['dose_mg_kg']} mg/kg mean ± SEM ({sample_text})"
        x_coords = [i + offset for i in range(len(periods))]
        for m_id, u, vals in rows:
            y_vals = [vals[p] for p in periods]
            line, = ax.plot(x_coords, y_vals, "o-", color=color, linewidth=.8, alpha=.4)
            parts = []
            if u.get("raw_cell_id"):
                parts.append(f"Cells: {u['raw_cell_id']}")
            for p in periods:
                if np.isfinite(vals[p]):
                    parts.append(f"{labels[p]}: {vals[p]:.4g} Hz")
            tag_unit_line(line, format_unit_identity(u, "mouse", extra=" | ".join(parts)),
                          individual=True, default_visible=False)
        means, sems = [], []
        for p in periods:
            p_vals = np.asarray([r[2][p] for r in rows if np.isfinite(r[2][p])], float)
            means.append(float(np.mean(p_vals)) if len(p_vals) else np.nan)
            sems.append(float(np.std(p_vals, ddof=1) / np.sqrt(len(p_vals))) if len(p_vals) > 1 else 0.0)
        means_arr, sems_arr = np.asarray(means, float), np.asarray(sems, float)
        if np.isfinite(means_arr).any():
            ax.errorbar(x_coords, means_arr, yerr=sems_arr,
                        fmt="o-", color=color, linewidth=2, capsize=4, label=grp_lbl, zorder=4)
            mean_sem_arrays.extend([means_arr, means_arr - sems_arr, means_arr + sems_arr])
        else:
            ax.plot([], [], "o-", color=color, label=grp_lbl)
    _set_mean_sem_ylim([ax], mean_sem_arrays, nonneg=True)
    stat_parts = []
    for p in periods:
        st = period_stats[p]
        p_txt = f"{st['test']} p={st['p_value']:.3g}" if np.isfinite(st["p_value"]) else st["test_status"]
        stat_parts.append(f"{labels[p]}: {p_txt}")
    ax.set(xticks=range(len(periods)), xticklabels=[labels[p] for p in periods],
           ylabel="Events / valid camera second (Hz)",
           title=f"Stage rate comparison\n{' | '.join(stat_parts)}")
    ax.legend(fontsize="x-small")
    fig.suptitle(f"{group_a['movement_type'].replace('_', ' ').title()} | Movement event rate comparison")
    return fig


def movement_trace_compare_figure(result, first, second):
    groups = result.get("movement_groups", [])
    group_a, group_b = groups[first["index"]], groups[second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different movement trace groups to compare")
    if (group_a["signal"], group_a["movement_type"]) != (group_b["signal"], group_b["movement_type"]):
        raise ValueError("Compared movement trace groups must match signal and movement type")
    base_a, base_b = group_movement_periods(group_a), group_movement_periods(group_b)
    if base_a != base_b:
        raise ValueError("Compared movement trace groups must use the same POST period mode")
    signal = group_a["signal"]
    ylabel = "ΔVm (mV)" if signal == "vm" else "ΔLFP (µV)"
    has_followup = bool(group_a.get("followup") or group_b.get("followup"))
    periods = (*base_a, "followup") if has_followup else base_a
    labels = movement_period_labels(result.get("movement_group_parameters") or group_a.get("period_parameters"))
    time_range = _active_time_range(result, "movement_results")
    stat_bin_s = _active_stat_bin(result, "movement_trace")
    fig = Figure(figsize=(max(9.8, 4.2 * len(periods) + 0.8), 6.2), constrained_layout=True)
    axes, strip_axes, _ = _build_compare_pvalue_grid(fig, n_cols=len(periods), sharex_cols=True, sharey_cols=True)
    def _extract_period_traces(group, period):
        ids, mat, objs = [], [], []
        n_t = len(group.get("time_s", ()))
        for u in group.get("units", ()):
            tr = np.asarray(u.get(period, []), float)
            if tr.size and np.isfinite(tr).any():
                ids.append(tuple(u["unit"]))
                mat.append(tr)
                objs.append(u)
        return ids, (np.asarray(mat, float) if mat else np.zeros((0, n_t), float)), objs
    ta, tb = np.asarray(group_a["time_s"], float), np.asarray(group_b["time_s"], float)
    mean_sem_arrays = []
    mean_sem_pairs = []
    for col_idx, (ax, p_ax, period) in enumerate(zip(axes, strip_axes, periods)):
        data_a = _extract_period_traces(group_a, period)
        data_b = _extract_period_traces(group_b, period)
        binned = _binned_compare_stats_core(
            ta, data_a[0], data_a[1], tb, data_b[0], data_b[1], stat_bin_s,
            unit_type=group_a["unit_type"], anchor=0.0, x_range=time_range,
        )
        stats = series_two_group_stats(ta, data_a[0], data_a[1], tb, data_b[0], data_b[1],
                                       unit_type=group_a["unit_type"], window_bounds=time_range)
        stats["pointwise_times"] = binned["centers"]
        stats["pointwise_p_values"] = binned["p_values"]
        stats["pointwise_tested"] = binned["n_valid"]
        stats["pointwise_sig_count"] = binned["n_sig_05"]
        p_label = labels[period]
        for group, times, (unit_ids, mat, objs), color in (
            (group_a, ta, data_a, "#1766a1"),
            (group_b, tb, data_b, "#c45b20"),
        ):
            title_lbl = f"{group['treatment']} {group['dose_mg_kg']} mg/kg | {group['region']}"
            if group.get("cell_type"):
                title_lbl += f" {group['cell_type']}"
            n_u = len(mat)
            n_m = len({u["mouse_id"] for u in objs})
            sample_text = format_sample_size(n_u, group["unit_type"], n_m)
            lbl = f"{title_lbl} mean ± SEM ({sample_text})"
            for u, row in zip(objs, mat):
                if np.isfinite(row).any():
                    ev_count = _unit_event_count(u, period, base_a)
                    u_line, = ax.plot(times, row, color=color, linewidth=.75, alpha=.35, zorder=1.5)
                    tag_unit_line(u_line, format_unit_identity(u, group["unit_type"],
                                  extra=f"Period: {p_label} | Events: {ev_count}"),
                                  individual=True, default_visible=False)
            if n_u:
                mean = np.nanmean(mat, axis=0)
                sem = np.nanstd(mat, axis=0, ddof=1) / np.sqrt(np.maximum(1, np.isfinite(mat).sum(axis=0))) if n_u > 1 else None
                ax.plot(times, mean, color=color, linewidth=1.8, zorder=3, label=lbl)
                mean_sem_arrays.append(mean)
                mean_sem_pairs.append((times, mean))
                if sem is not None and np.isfinite(sem).any():
                    sem_clean = np.where(np.isfinite(sem), sem, 0.0)
                    ax.fill_between(times, mean - sem, mean + sem, color=color, alpha=.18, zorder=2)
                    mean_sem_arrays.extend([mean - sem_clean, mean + sem_clean])
                    mean_sem_pairs.extend([(times, mean - sem_clean), (times, mean + sem_clean)])
            else:
                ax.plot([], [], color=color, label=lbl)
        ax.axvline(0, color="orange", linestyle="--")
        ax.axhline(0, color=".5", linestyle=":", linewidth=.7)
        ax.legend(fontsize="x-small")
        ax.set(title=f"{p_label} event-aligned trace\n{_format_nonparametric_stat_text(stats)}")
        draw_pvalue_strip(p_ax, binned["edges"], binned["p_values"], zero_line=True, zero_color="orange")
        if col_idx > 0:
            p_ax.set_ylabel("")
        p_ax.set_xlabel("Seconds from movement onset")
    axes[0].set_ylabel(ylabel)
    if time_range is not None:
        _apply_time_range_to_axes(axes, time_range, mean_sem_pairs)
    else:
        _set_mean_sem_ylim(axes, mean_sem_arrays)
    fig.suptitle(f"{group_a['movement_type'].replace('_', ' ').title()} | {signal.upper()} event-aligned comparison")
    return fig


def movement_heatmap_compare_figure(result, first, second):
    groups = result.get("movement_groups", [])
    group_a, group_b = groups[first["index"]], groups[second["index"]]
    if first["index"] == second["index"]:
        raise ValueError("Choose two different movement trace groups to compare")
    if (group_a["signal"], group_a["movement_type"]) != (group_b["signal"], group_b["movement_type"]):
        raise ValueError("Compared movement heatmaps must match signal and movement type")
    base_a, base_b = group_movement_periods(group_a), group_movement_periods(group_b)
    if base_a != base_b:
        raise ValueError("Compared movement heatmaps must use the same POST period mode")
    val_unit = "mV" if group_a["signal"] == "vm" else "µV"
    has_followup = bool(group_a.get("followup") or group_b.get("followup"))
    periods = (*base_a, "followup") if has_followup else base_a
    labels = movement_period_labels(result.get("movement_group_parameters") or group_a.get("period_parameters"))
    fig = Figure(figsize=(max(9.0, 4.2 * len(periods)), 7.5), constrained_layout=True)
    axes = fig.subplots(2, len(periods), sharex=True, squeeze=False)
    for row_idx, group in enumerate((group_a, group_b)):
        title_lbl = f"{group['treatment']} {group['dose_mg_kg']} mg/kg | {group['region']}"
        if group.get("cell_type"):
            title_lbl += f" {group['cell_type']}"
        for col_idx, period in enumerate(periods):
            ax = axes[row_idx, col_idx]
            p_label = labels[period]
            matrix = np.asarray([unit.get(period, np.full_like(group["time_s"], np.nan)) for unit in group["units"]], float)
            row_valid = np.isfinite(matrix).any(axis=1) if matrix.ndim == 2 and len(matrix) else np.zeros(0, dtype=bool)
            n_u = int(row_valid.sum())
            n_m = len({u["mouse_id"] for u, ok in zip(group["units"], row_valid) if ok})
            sample_text = format_sample_size(n_u, group["unit_type"], n_m)
            if np.isfinite(matrix).any():
                img = ax.imshow(matrix, aspect="auto", interpolation="none", origin="lower",
                                extent=[group["time_s"][0], group["time_s"][-1], 0, len(matrix)], cmap="coolwarm")
                row_labels = [format_unit_identity(u, group["unit_type"], extra=f"Period: {p_label}")
                              for u in group["units"]]
                tag_unit_heatmap(img, row_labels, group["time_s"], matrix, value_unit=val_unit, period_label=p_label)
            else:
                ax.text(.5, .5, f"No units meet the {group['min_events_per_unit_period']}-event minimum",
                        ha="center", va="center", transform=ax.transAxes)
            ax.axvline(0, color="black", linestyle="--", label=f"{p_label} ({sample_text})")
            ax.set(ylabel=f"{group['unit_type']}s", title=f"{title_lbl} | {p_label}")
            if len(matrix):
                ax.set_yticks(np.arange(len(matrix)) + .5, [f"#{i + 1}" for i in range(len(matrix))], fontsize=7.5)
            ax.legend(loc="upper right", fontsize="x-small", framealpha=.85)
    for ax in axes[-1]:
        ax.set_xlabel("Seconds from movement onset")
    fig.suptitle(f"{group_a['movement_type'].replace('_', ' ').title()} | {group_a['signal'].upper()} {' / '.join(labels[p] for p in periods)} heatmap comparison")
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


def _power_ap_removed(result, choice, params):
    groups = result.get("groups") or ()
    records = result.get("records") or ()
    found = None
    first = choice.get("first")
    if isinstance(first, dict) and "index" in first and 0 <= first["index"] < len(groups):
        group = groups[first["index"]]
        found = group.get("power_ap_removal_applied")
        if found is None and "power_series" in group:
            found = group["power_series"].get("ap_removal_applied")
    elif choice_level(choice) == "individual" and "index" in choice and 0 <= choice["index"] < len(records):
        sig = choice.get("signal", "vm")
        found = records[choice["index"]].get("signals", {}).get(sig, {}).get("spectrum", {}).get("ap_removal_applied")
    elif "index" in choice and 0 <= choice["index"] < len(groups):
        group = groups[choice["index"]]
        found = group.get("power_ap_removal_applied")
        if found is None and "power_series" in group:
            found = group["power_series"].get("ap_removal_applied")
    if found is not None:
        return bool(found)
    return bool(getattr(params, "vm_power_remove_ap", False))


def _compare_vm_power_note(result, choice, params):
    groups = result.get("groups") or ()
    first = choice.get("first")
    if isinstance(first, dict) and "index" in first and 0 <= first["index"] < len(groups):
        signal = groups[first["index"]].get("signal")
    else:
        signal = choice.get("signal")
    if signal == "vm" and _power_ap_removed(result, choice, params):
        return " Vm input: AP-removed Vm (applied per-recording AP removal)."
    return ""


def method_caption(result, choice):
    p = GroupParameters(**result["parameters"])
    if choice["kind"] == "ramp_compare":
        return ("One change per eligible cell; complete PRE/comparison pairs after ramp and mouse/cell exclusions. "
                "Points: cells; black: mean ± SEM. Independent groups; two-sided Mann–Whitney U (unadjusted).")
    if choice["kind"] == "recording_intervals":
        return ("Post-infusion Vm durations and consecutive inter-cell infusion intervals within each mouse/date "
                "grouped by Vm -> Brain region -> Cell type -> Treatment -> Dose (separating First drug infusion "
                "— including after Saline while keeping elapsed time from Saline — vs Subsequent drug infusion; "
                "Mean ± SEM + individual cells; exported to post_infusion_intervals.csv and post_infusion_interval_groups.csv).")
    if choice["kind"] == "recording_intervals_compare":
        return ("Two-group comparison of post-infusion recording intervals (Mean ± SEM + individual cells; "
                "drug groups separated into First drug infusion vs Subsequent drug infusion). "
                "Independent groups compared via two-sided Mann–Whitney U (unadjusted).")
    if choice["kind"] == "paired_metric_compare":
        note = _compare_vm_power_note(result, choice, p) if choice.get("first", {}).get("kind") == "power" else ""
        return ("Two-group comparison of paired PRE/POST unit metrics and Δ(POST − PRE) change (Mean ± SEM + individual units). "
                "Non-parametric two-sided Mann–Whitney U (independent) or Wilcoxon signed-rank (paired)." + note)
    if choice["kind"] == "psd_compare":
        return (f"Two-group comparison of POST PSD and ΔPSD (POST − PRE) (Hann {p.spectral_window_s:g} s, "
                f"step {p.spectral_step_s:g} s; {_active_stat_bin(result, 'psd'):g}-Hz bins). "
                "Non-parametric two-sided Mann–Whitney U / Wilcoxon across band and frequency bins."
                + _compare_vm_power_note(result, choice, p))
    if choice["kind"] == "power_series_compare":
        return (f"Two-group comparison of unsmoothed {p.bin_power_low_hz:g}–{p.bin_power_high_hz:g} Hz band power "
                f"(Mean ± SEM; {_active_stat_bin(result, 'power_series'):g}-s stat bins). "
                "Non-parametric two-sided Mann–Whitney U / Wilcoxon on post-onset values and time bins."
                + _compare_vm_power_note(result, choice, p))
    if choice["kind"] == "heatmap_compare":
        return (f"Side-by-side group spectrograms (Hann {p.spectral_window_s:g} s, step {p.spectral_step_s:g} s; "
                "shared PSD color scale)." + _compare_vm_power_note(result, choice, p))
    if choice["kind"] == "movement_bins_compare":
        return (f"Two-group comparison of {p.movement_interval_s:g}-s movement event rates "
                f"(first infusion per treatment/mouse, allowing switched treatments; mouse Mean ± SEM; "
                f"{_active_stat_bin(result, 'movement_bins'):g}-s stat bins). "
                "Non-parametric two-sided Mann–Whitney U (independent) or Wilcoxon signed-rank (shared mice) on post-onset rates and bins.")
    if choice["kind"] in {"movement_rate_compare", "movement_trace_compare", "movement_heatmap_compare"}:
        labels = movement_period_labels(result.get("movement_group_parameters"))
        active = movement_periods(result.get("movement_group_parameters"))
        stage_text = (f"{labels['pre']} and {labels['post']}" if active == ("pre", "post")
                      else f"{labels['pre']}, {labels['early']}, and {labels['late']}")
        if choice["kind"] == "movement_rate_compare":
            return (f"Two-group comparison of {stage_text} movement event rates (mouse Mean ± SEM). "
                    "Non-parametric two-sided Mann–Whitney U (independent) or Wilcoxon signed-rank (shared mice).")
        if choice["kind"] == "movement_trace_compare":
            return (f"Two-group comparison of {stage_text} movement-aligned traces (Mean ± SEM; "
                    f"{_active_stat_bin(result, 'movement_trace'):g}-s stat bins). "
                    "Non-parametric two-sided Mann–Whitney U / Wilcoxon across time window and bins.")
        return f"Side-by-side {stage_text} movement-aligned individual-unit heatmaps."
    if choice["kind"] == "bins_compare":
        stat_bin_s = _active_stat_bin(result, "bins")
        mode_note = (f"each curve subtracts its recording PRE baseline ({p.pre_start_s:g}…{p.pre_end_s:g} s from first onset)"
                     if result.get("display_settings", {}).get("interval_mode", "absolute") == "delta"
                     else "absolute interval values")
        length_mode = choice.get("length_mode") or choice.get("first", {}).get("length_mode") or "full"
        if length_mode == "shortest":
            left, right = bin_series(result, choice["first"]), bin_series(result, choice["second"])
            _, cutoff_end_s = _shortest_recording_cutoff(result, choice["first"], left, choice["second"], right, "bins")
            span_note = (f"truncated post-onset to shortest recording across both groups (≤ {cutoff_end_s:g} s; full PRE retained); "
                         f"stats on post-onset [0, {cutoff_end_s:g} s] bins."
                         if cutoff_end_s is not None
                         else "no shared post-onset data across both groups; full PRE retained.")
            return (f"Nonoverlapping {p.interval_s:g}-s half-open intervals; coverage ≥ {p.min_coverage:.0%}; {mode_note}; "
                    f"{span_note} {stat_bin_s:g}-s stat bins; Vm group curves weight eligible cells equally; two-sided Mann–Whitney U / Wilcoxon.")
        return (f"Nonoverlapping {p.interval_s:g}-s half-open intervals; coverage ≥ {p.min_coverage:.0%}; {mode_note}. "
                f"{stat_bin_s:g}-s stat bins; Vm group curves weight eligible cells equally; two-sided Mann–Whitney U / Wilcoxon on post-onset and per-bin values.")
    if choice["kind"] == "moving_compare":
        stat_bin_s = _active_stat_bin(result, "moving")
        length_mode = choice.get("length_mode") or choice.get("first", {}).get("length_mode") or "full"
        if length_mode == "shortest":
            left, right = moving_series(result, choice["first"]), moving_series(result, choice["second"])
            _, cutoff_end_s = _shortest_recording_cutoff(result, choice["first"], left, choice["second"], right, "moving")
            span_note = (f"truncated post-onset to shortest recording across both groups (≤ {cutoff_end_s:g} s; full PRE retained); "
                         f"stats on post-onset [0, {cutoff_end_s:g} s] windows."
                         if cutoff_end_s is not None
                         else "no shared post-onset data across both groups; full PRE retained.")
            return (f"Centered {p.moving_window_s:g}-s moving windows every {p.moving_step_s:g} s; "
                    f"coverage ≥ {p.min_coverage:.0%}; each curve subtracts its recording PRE baseline "
                    f"({p.pre_start_s:g}…{p.pre_end_s:g} s from first onset); {span_note} "
                    f"{stat_bin_s:g}-s stat bins; Group LFP curves use the first trial per mouse/condition; Vm curves weight cells equally; "
                    "two-sided Mann–Whitney U / Wilcoxon.")
        return (f"Centered {p.moving_window_s:g}-s moving windows every {p.moving_step_s:g} s; "
                f"coverage ≥ {p.min_coverage:.0%}; each curve subtracts its recording PRE baseline "
                f"({p.pre_start_s:g}…{p.pre_end_s:g} s from first onset). "
                f"{stat_bin_s:g}-s stat bins; Group LFP curves use the first trial per mouse/condition; Vm curves weight cells equally; "
                "two-sided Mann–Whitney U / Wilcoxon on post-onset and per-bin values.")
    if choice["kind"] in {"movement_bins", "movement_individual_bins"}:
        return (f"Nonoverlapping {p.movement_interval_s:g}-s intervals; half-open bounds; "
                f"coverage >= {p.min_coverage:.0%}; count / valid camera exposure. "
                "No minimum event count per interval. First infusion per mouse/treatment (allowing first switched treatment); weight mice equally.")
    if choice["kind"].startswith("movement_"):
        m = MovementParameters(**result.get("movement_parameters", {}))
        mgp = MovementGroupParameters.from_value(result.get("movement_group_parameters"))
        labels = movement_period_labels(mgp)
        active = movement_periods(mgp)
        stage_text = (f"{labels['pre']} and {labels['post']}" if active == ("pre", "post")
                      else f"{labels['pre']}, {labels['early']}, and {labels['late']}")
        minimum = mgp.min_events_per_unit_period
        return (f"Reviewed onsets; threshold {m.threshold_z:g} z, quiet baseline {m.baseline_s:g} s; "
                f"{stage_text}; epoch −{m.epoch_pre_s:g}…+{m.epoch_post_s:g} s; "
                f"Vm/LFP baseline {m.epoch_baseline_start_s:g}…{m.epoch_baseline_end_s:g} s; "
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
        if signal == "vm":
            text = ("AP-removed Vm (applied per-recording AP removal)"
                    if _power_ap_removed(result, choice, p) else "Recorded Vm: APs retained")
        else:
            text = "Recorded LFP: no bandpass filtering"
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
    default_titles = {
        "ramp_compare": "Ramp change comparison",
        "bins_compare": "Interval summaries comparison",
        "moving_compare": "Moving summaries comparison",
        "paired_metric_compare": "Paired metric comparison",
        "psd_compare": "PSD comparison",
        "power_series_compare": "Power time-course comparison",
        "heatmap_compare": "Heatmap comparison",
        "recording_intervals_compare": "Recording intervals comparison",
        "movement_bins_compare": "Movement interval rate comparison",
        "movement_rate_compare": "Movement event rate comparison",
        "movement_trace_compare": "Movement trace comparison",
        "movement_heatmap_compare": "Movement heatmap comparison",
    }
    fig._preview_title = choice.get("title", default_titles.get(choice["kind"], "Moving summaries comparison"))
    original = fig._suptitle.get_text() if fig._suptitle else ""
    fig.suptitle((original + "\n" if original else "") + method_caption(result, choice), fontsize=11)
    signal = choice.get("signal", "")
    metric_name = choice.get("metric", "")
    if not signal and isinstance(choice.get("first"), dict):
        first = choice["first"]
        signal = first.get("signal", "")
        if not metric_name:
            metric_name = first.get("metric", "") or ("comparison_power" if first.get("kind") == "power" else "")
        if not signal and "index" in first:
            collection = result.get("movement_groups", []) if first["kind"].startswith("movement_") else result.get("groups", [])
            if choice_level(first) != "individual" and first["index"] is not None and first["index"] < len(collection):
                signal = collection[first["index"]].get("signal", "")
    if not signal and "index" in choice:
        collection = result.get("movement_groups", []) if choice["kind"].startswith("movement_") else result.get("groups", [])
        if choice_level(choice) != "individual" and choice["index"] is not None and choice["index"] < len(collection):
            signal = collection[choice["index"]]["signal"]
    length_mode = choice.get("length_mode") or (
        choice["first"].get("length_mode") if isinstance(choice.get("first"), dict) else ""
    ) or ""
    family_parts = [choice["kind"], signal, metric_name, choice.get("view", "")]
    if length_mode == "shortest":
        family_parts.append("shortest")
    family = "|".join(str(x) for x in family_parts)
    if signal == "lfp":
        if choice["kind"] in {"power", "psd", "individual_psd", "power_series", "individual_power_series",
                              "heatmap", "individual", "psd_compare", "power_series_compare", "heatmap_compare"} or metric_name in {"power", "comparison_power"}:
            for ax in fig.axes:
                if getattr(ax, "_is_pvalue_strip", False) or getattr(ax, "_is_pvalue_colorbar", False):
                    continue
                colorbar = getattr(ax, "_colorbar", None)
                if choice["kind"] in {"heatmap", "individual", "heatmap_compare"} and colorbar is None:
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
        units = ("mV" if group["signal"] == "vm" else "µV")
        if choice["metric"] == "comparison_power":
            units += "²"
        time_labels = ["PRE", "Immediate POST", "Later follow-up"]
        for unit_id, row in zip(info.get("units", ()), info["values"]):
            u_line, = ax.plot(range(3), row, "o-", color=".7", linewidth=.8)
            extra = ", ".join(f"{lbl}: {val:.4g} {units}" for lbl, val in zip(time_labels, row) if np.isfinite(val))
            tag_unit_line(u_line, format_unit_identity(unit_id, group["unit_type"], extra=extra),
                          individual=True, default_visible=True)
        n_u = int(info["pre_followup"]["n"])
        m_counts = np.asarray(info.get("mouse_count", []), dtype=int)
        n_m = int(np.max(m_counts)) if len(m_counts) else len({u[0] for u in info.get("units", ()) if u})
        sample_text = format_sample_size(n_u, group["unit_type"], n_m)
        ax.errorbar(range(3), info["mean"], yerr=np.where(np.isfinite(info["sem"]), info["sem"], 0),
                    fmt="ko-", capsize=4, label=f"Group mean ± SEM ({sample_text})")
        ax.set(xticks=range(3), xticklabels=time_labels,
               ylabel=f"{choice['metric'].replace('_', ' ').title()} ({units})", title=choice["title"])
        ax.legend(fontsize="small")
        fig.suptitle(f"{choice['title']}\nPaired N={info['pre_followup']['n']} {group['unit_type']}s for PRE vs follow-up")
        return fig
    if choice["kind"] == "moving_compare":
        return moving_compare_figure(result, choice["first"], choice["second"], length_mode=choice.get("length_mode"))
    if choice["kind"] == "bins_compare":
        return bin_compare_figure(result, choice["first"], choice["second"], length_mode=choice.get("length_mode"))
    if choice["kind"] == "paired_metric_compare":
        return paired_metric_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "psd_compare":
        return psd_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "power_series_compare":
        return power_series_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "heatmap_compare":
        return heatmap_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "recording_intervals":
        return recording_intervals_figure(result, choice)
    if choice["kind"] == "recording_intervals_compare":
        return recording_intervals_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "movement_bins_compare":
        return movement_bins_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "movement_rate_compare":
        return movement_rate_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "movement_trace_compare":
        return movement_trace_compare_figure(result, choice["first"], choice["second"])
    if choice["kind"] == "movement_heatmap_compare":
        return movement_heatmap_compare_figure(result, choice["first"], choice["second"])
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
        group = result["movement_groups"][choice["index"]]
        labels = movement_period_labels(result.get("movement_group_parameters") or group.get("period_parameters"))
        return movement_group_figure(
            group, choice["kind"], choice["title"], period_labels=labels,
            time_range=_active_time_range(result, "movement_results"),
        )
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
        sample_text = format_sample_size(len(group["units"]), group["unit_type"], group["mouse_count"])
        return _heatmap(group_heatmap(result, group, display),
                        choice["title"] + f" | {group['unit_type']}-weighted ({sample_text})",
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
            ap_applied = bool(group.get("power_ap_removal_applied",
                                        group.get("power_series", {}).get("ap_removal_applied", False)))
            input_sig = group.get("power_input_signal",
                                  group.get("power_series", {}).get("input_signal",
                                                                    "ap_removed" if ap_applied else "recorded"))
            identity["power_input_signal"] = input_sig
            identity["power_ap_removal_applied"] = ap_applied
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
                post_infusion_intervals=recording_interval_rows(result),
                post_infusion_interval_groups=export_recording_interval_group_tables(result),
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
        base_periods = group_movement_periods(group)
        counts = _movement_period_counts(group)
        for unit in group["units"]:
            for period in base_periods + (("followup",) if "followup" in unit else ()):
                if group["signal"] == "rate":
                    units.append(dict(identity, unit=json.dumps(unit["unit"]), mouse_id=unit["mouse_id"],
                                      trial_id=unit.get("trial_id", ""), trial_label=unit.get("trial_label", ""),
                                      period=period, event_count=_unit_event_count(unit, period, base_periods),
                                      eligible=_unit_eligible(unit, period, base_periods),
                                      paired_eligible=unit["paired_eligible"],
                                      valid_duration_s=_unit_valid_duration(unit, period, base_periods),
                                      min_events_per_unit_period=group["min_events_per_unit_period"],
                                      rate_hz=unit.get(period, np.nan)))
                else:
                    u_vals = unit.get(period)
                    if u_vals is None:
                        u_vals = np.full(len(group["time_s"]), np.nan)
                    for time, value in zip(group["time_s"], u_vals):
                        units.append(dict(identity, unit=json.dumps(unit["unit"]), mouse_id=unit["mouse_id"],
                                      trial_id=unit.get("trial_id", ""), trial_label=unit.get("trial_label", ""),
                                          period=period, time_s=time, mean=value,
                                          event_count=_unit_event_count(unit, period, base_periods),
                                          eligible=_unit_eligible(unit, period, base_periods),
                                          min_events_per_unit_period=group["min_events_per_unit_period"]))
        if group["signal"] == "rate":
            p_stats = group.get("period_statistics", {})
            pp = MovementGroupParameters.from_value(group.get("period_parameters") or result.get("movement_group_parameters"))
            if base_periods == ("pre", "post"):
                stats = p_stats.get("pre_post", group["statistics"])
                groups.append(dict(identity, post_mode="post", n=stats["n"],
                                   pre_mean=group.get("pre_mean", np.nan),
                                   post_mean=group.get("post_mean", stats["mean"][1]),
                                   pre_sem=group.get("pre_sem", np.nan),
                                   post_sem=group.get("post_sem", stats["sem"][1]),
                                   pre_n=group.get("pre_n", 0),
                                   post_n=group.get("post_n", stats["n"]),
                                   pre_included_events=counts.get("pre", 0),
                                   post_included_events=counts.get("post", 0),
                                   min_events_per_unit_period=group["min_events_per_unit_period"],
                                   pre_post_p_value=stats["p_value"],
                                   delta_mean=stats["delta_mean"], p_value=stats["p_value"],
                                   test=stats["test"], test_status=stats["test_status"]))
                if group.get("followup"):
                    later = group["followup"]
                    groups.append(dict(identity, post_mode="post", period="later_followup", n=later["n"],
                        mean=later["mean"], sem=later.get("sem", np.nan),
                        included_events=later["included_events"],
                        min_events_per_unit_period=group["min_events_per_unit_period"],
                        pre_followup_p_value=later.get("pre_followup", {}).get("p_value", np.nan),
                        post_followup_p_value=later.get("post_followup", {}).get("p_value", np.nan)))
            else:
                stats = p_stats.get("early_late", group["statistics"])
                groups.append(dict(identity, post_mode="early_late", n=stats["n"],
                                   pre_mean=group.get("pre_mean", np.nan),
                                   early_mean=group.get("early_mean", stats["mean"][0]),
                                   late_mean=group.get("late_mean", stats["mean"][1]),
                                   pre_sem=group.get("pre_sem", np.nan),
                                   early_sem=group.get("early_sem", stats["sem"][0]),
                                   late_sem=group.get("late_sem", stats["sem"][1]),
                                   pre_n=group.get("pre_n", 0),
                                   early_n=group.get("early_n", stats["n"]),
                                   late_n=group.get("late_n", stats["n"]),
                                   pre_included_events=counts.get("pre", 0),
                                   early_included_events=counts.get("early", 0),
                                   late_included_events=counts.get("late", 0),
                                   early_start_min=pp.early_start_min,
                                   early_end_min=pp.early_end_min,
                                   late_start_min=pp.late_start_min,
                                   late_end_min=pp.late_end_min,
                                   min_events_per_unit_period=group["min_events_per_unit_period"],
                                   pre_early_p_value=p_stats.get("pre_early", {}).get("p_value", np.nan),
                                   pre_late_p_value=p_stats.get("pre_late", {}).get("p_value", np.nan),
                                   early_late_p_value=stats["p_value"],
                                   delta_mean=stats["delta_mean"], p_value=stats["p_value"],
                                   test=stats["test"], test_status=stats["test_status"]))
                if group.get("followup"):
                    later = group["followup"]
                    groups.append(dict(identity, post_mode="early_late", period="later_followup", n=later["n"],
                        mean=later["mean"], sem=later.get("sem", np.nan),
                        included_events=later["included_events"],
                        min_events_per_unit_period=group["min_events_per_unit_period"],
                        pre_followup_p_value=later.get("pre_followup", {}).get("p_value", np.nan),
                        early_followup_p_value=later.get("early_followup", later.get("pre_followup", {})).get("p_value", np.nan),
                        late_followup_p_value=later.get("late_followup", {}).get("p_value", np.nan)))
        else:
            for period in base_periods + (("followup",) if group.get("followup") else ()):
                summary = group["followup"] if period == "followup" else None
                mean_arr = summary["mean"] if summary else group.get(period+"_mean", np.full(len(group["time_s"]), np.nan))
                sem_arr = summary["sem"] if summary else group.get(period+"_sem", np.full(len(group["time_s"]), np.nan))
                n_arr = summary["n"] if summary else group.get(period+"_n", np.zeros(len(group["time_s"]), int))
                mice_arr = summary["mouse_count"] if summary else group.get(period+"_mice", np.zeros(len(group["time_s"]), int))
                inc_ev = summary["included_events"] if summary else counts.get(period, 0)
                for i, time in enumerate(group["time_s"]):
                    groups.append(dict(identity, period=period, time_s=time,
                                       mean=mean_arr[i], sem=sem_arr[i],
                                       n=n_arr[i], mouse_count=mice_arr[i],
                                       included_events=inc_ev,
                                       min_events_per_unit_period=group["min_events_per_unit_period"]))
    return dict(movement_events=events, movement_reviews=reviews, movement_recordings=recordings,
                movement_units=units, movement_groups=groups)


def export_moving_tables(result):
    """Long-format native-window, biological-unit, and group moving results."""
    recordings, units, groups = [], [], []
    metrics = ("mean",)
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
                for metric in metrics:
                    recordings.append(dict(base, metric=metric, value=moving[metric][i],
                        baseline=moving["baseline_"+metric], delta=moving[metric+"_delta"][i],
                        reason=moving[metric+"_reason"][i],
                        delta_reason=moving[metric+"_delta_reason"][i],
                        valid_duration_s=moving["valid_duration_s"][i],
                        coverage=moving["coverage"][i],
                        spike_count=""))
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
        n_u, _ = series_sample_counts(data["units"], lambda u: u["rate_hz"])
        sample_text = format_sample_size(n_u, "mouse")
        for unit in data["units"]:
            u_line, = ax.plot(data["time_s"], unit["rate_hz"], color=".75", linewidth=.7)
            tag_unit_line(u_line, format_unit_identity(unit["mouse_id"], "mouse"),
                          individual=True, default_visible=True)
        has_sem = sem is not None and np.isfinite(sem).any()
        mean_lbl = f"Group mean ± SEM ({sample_text})" if has_sem else f"Group mean ({sample_text})"
    else:
        mean_lbl = "Recording"
    ax.plot(data["time_s"], mean, "o-", color="black", markersize=3, label=mean_lbl)
    if sem is not None:
        ax.fill_between(data["time_s"], mean-sem, mean+sem, color="black", alpha=.15)
    if individual:
        for start, stop in record["infusion_intervals_s"]:
            ax.axvspan(start, stop, color="grey", alpha=.2)
    ax.axvline(0, color=".5", linestyle="--", linewidth=.7)
    ax.set(xlabel="Seconds from first measured infusion onset", ylabel="Events / valid camera second (Hz)",
           title=choice["title"]+f" | {data['interval_s']:g}-second intervals")
    time_range = _active_time_range(result, "movement_rates")
    if time_range is not None:
        pairs = [(data["time_s"], mean)]
        if sem is not None:
            pairs.extend([(data["time_s"], mean - sem), (data["time_s"], mean + sem)])
        _apply_time_range_to_axes([ax], time_range, pairs, nonneg=True)
    ax.legend(fontsize="small")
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
            elif choice["kind"] == "recording_intervals":
                region = (result["groups"][choice["index"]]["region"]
                          if choice.get("index") is not None else "All_cells")
                figure_folder = folder / "Whole_cell" / safe_component(region or "All_cells", "Brain region")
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
        if "membrane_parameters" in resistance:
            atomic_json(folder / "membrane_parameters.json", resistance["membrane_parameters"])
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

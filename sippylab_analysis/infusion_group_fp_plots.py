"""Publication-grade Fiber Photometry group figures and versioned exports."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
from matplotlib.figure import Figure

from .infusion_dataset import _write_node
from .infusion_figure_interactive import (
    format_sample_size,
    format_unit_identity,
    tag_unit_line,
    tag_unit_scatter,
)
from .infusion_figure_layout import prepare_figure, save_exact_figure
from .infusion_fp import BLEACH_MODEL_LABELS, format_bleach_summary
from .infusion_group_fp import FPAnalysisParameters
from .infusion_group_plots import (
    _apply_time_range_to_axes,
    _binned_compare_stats_core,
    draw_pvalue_colorbar,
    draw_pvalue_strip,
)
from .video_storage import atomic_json, check_cancel, reserve_run, safe_component


COLOR_PALETTE = {"red": "#c92a2a", "green": "#2b8a3e"}
COMPARE_PALETTE = ("#ad4057", "#1c7585")


def _metric_label(metric: str) -> str:
    return "Z-score (SD)" if metric == "z" else "ΔF/F₀ (%)"


def _save_fig_multi(fig: Figure, save_dir: Path, base: str, *, save_ai: bool = False) -> None:
    for ext in (("png", "svg", "ai") if save_ai else ("png", "svg")):
        save_exact_figure(fig, Path(save_dir) / f"{base}.{ext}")


def fp_individual_figure(record: dict, params: FPAnalysisParameters, *, time_range=None, presets=None) -> Figure:
    """2-row individual FP session figure: demod envelope + F0 fit above, normalized response below."""
    fig = Figure(figsize=(9.5, 6.2))
    ax_top, ax_bot = fig.subplots(2, 1, sharex=True)

    b = record["bleach"]
    t_rel = record["rel_time_s"]
    shift = record["time_origin_s"]
    f_start, f_end = b["fit_start_s"] - shift, b["fit_end_s"] - shift
    ax_top.axvspan(f_start, f_end, color="#d0ebff", alpha=0.45, label=f"Baseline [{f_start:.1f}, {f_end:.1f}) s")
    for on, off in record["rel_infusion_intervals_s"]:
        ax_top.axvspan(on, off, color="#ffc9c9", alpha=0.45)
        ax_bot.axvspan(on, off, color="#ffc9c9", alpha=0.45, label="Infusion")
        ax_top.axvline(on, color="#c92a2a", linestyle="--", linewidth=0.9)
        ax_bot.axvline(on, color="#c92a2a", linestyle="--", linewidth=0.9)

    col = COLOR_PALETTE.get(record["fp_color"], "#222222")
    ax_top.plot(t_rel, b["envelope"], color=col, linewidth=0.9, alpha=0.85, label="Demod envelope")
    ax_top.plot(t_rel, b["predicted_f0"], color="#1864ab", linestyle="--", linewidth=1.4,
                label=f"{BLEACH_MODEL_LABELS[params.bleach_model]} F₀")
    ax_top.set_ylabel("Fluorescence (V)")
    r2_txt = f"R²={b['fit_r2']:.3f}" if np.isfinite(b["fit_r2"]) else "R²=n/a"
    ax_top.set_title(
        f"{format_bleach_summary(params.bleach_model, b['fit_params'])} · {r2_txt} · RMSE={b['fit_rmse']:.3g}",
        fontsize=9.5,
    )
    ax_top.legend(loc="upper right", fontsize=8, framealpha=0.85)

    vals = record["values"]
    smoothed = record["smoothed_values"]
    ax_bot.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.9)
    if smoothed is not None:
        ax_bot.plot(t_rel, vals, color=col, linewidth=0.6, alpha=0.35, label="Unfiltered")
        ax_bot.plot(t_rel, smoothed, color=col, linewidth=1.4, label=f"Smoothed ({params.smooth_s:g} s)")
    else:
        ax_bot.plot(t_rel, vals, color=col, linewidth=1.0, label=_metric_label(params.signal_metric))
    ax_bot.set_ylabel(_metric_label(params.signal_metric))
    ax_bot.set_xlabel("Time relative to 1st infusion (s)" if record["first_infusion_s"] is not None else "Sweep time (s)")

    if time_range is not None:
        _apply_time_range_to_axes([ax_top], time_range, [(t_rel, b["envelope"]), (t_rel, b["predicted_f0"])])
        _apply_time_range_to_axes([ax_bot], time_range, [(t_rel, smoothed if smoothed is not None else vals)])

    meta = record["metadata"]
    fig.suptitle(
        f"{meta['mouse_id']} | {record['fp_color'].upper()} {record['virus']} ({record['fp_region']}) | "
        f"{meta['treatment']} {meta['dose_mg_kg']} mg/kg | {meta['session_id']}",
        fontsize=10.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig._preview_title = f"FP Individual — {meta['mouse_id']} {meta['session_id']} ({record['fp_color']})"
    return prepare_figure(fig, "fp_individual", presets)


def fp_group_timecourse_figure(group: dict, params: FPAnalysisParameters, *, time_range=None, presets=None) -> Figure:
    """Group Mean ± SEM time-course with interactive hoverable per-mouse traces."""
    fig = Figure(figsize=(9.2, 5.2))
    ax = fig.add_subplot(1, 1, 1)
    t = group["time_s"]
    mean, sem = group["mean"], group["sem"]
    col = COLOR_PALETTE.get(group["fp_color"], "#1c7585")

    ax.axvline(0.0, color="#a64a40", linestyle="--", linewidth=1.0, label="1st infusion onset")
    ax.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.9)
    for u in group["units"]:
        line, = ax.plot(t, u["trace"], color=col, alpha=0.28, linewidth=0.8)
        tag_unit_line(line, f"Mouse: {u['mouse_id']} ({u['session_count']} session(s))")

    valid = np.isfinite(mean)
    if np.any(valid):
        lo = np.where(np.isfinite(sem), mean - sem, mean)
        hi = np.where(np.isfinite(sem), mean + sem, mean)
        ax.fill_between(t, lo, hi, color=col, alpha=0.22)
    n_txt = format_sample_size(group["mouse_count"], "mouse")
    ax.plot(t, mean, color=col, linewidth=2.0,
            label=f"{group['title']} ({n_txt}, {group['session_count']} sessions)")

    ax.set_xlabel("Time relative to 1st infusion (s)")
    ax.set_ylabel(_metric_label(group["signal_metric"]))
    ax.set_title(f"FP Group Time-Course ({BLEACH_MODEL_LABELS[params.bleach_model]})")
    if time_range is not None:
        lo_arr = np.where(np.isfinite(sem), mean - sem, mean)
        hi_arr = np.where(np.isfinite(sem), mean + sem, mean)
        _apply_time_range_to_axes([ax], time_range, [(t, mean), (t, lo_arr), (t, hi_arr)])
    ax.legend(loc="upper right", fontsize=8.5, framealpha=0.85)
    fig.tight_layout()
    fig._preview_title = f"FP Group — {group['title']}"
    return prepare_figure(fig, "fp_group_timecourse", presets)


def fp_group_bins_figure(group: dict, params: FPAnalysisParameters, *, time_range=None, presets=None) -> Figure:
    """1x2 figure: fixed-interval binned Mean ± SEM on left, PRE vs POST per-mouse pairs on right."""
    fig = Figure(figsize=(10.2, 4.8))
    ax_bin, ax_pp = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.2, 1.0]})
    col = COLOR_PALETTE.get(group["fp_color"], "#1c7585")

    bc, bm, bs = group["bin_centers_s"], group["bin_mean"], group["bin_sem"]
    ax_bin.axvline(0.0, color="#a64a40", linestyle="--", linewidth=1.0)
    ax_bin.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.9)
    for u in group["units"]:
        if len(bc):
            line, = ax_bin.plot(bc, u["bins"], color=col, alpha=0.25, linewidth=0.8)
            tag_unit_line(line, f"Mouse: {u['mouse_id']}")
    if len(bc):
        ax_bin.errorbar(bc, bm, yerr=bs, color=col, marker="o", markersize=3.5, linewidth=1.6, capsize=2.5,
                        label=f"Mean ± SEM ({format_sample_size(group['mouse_count'], 'mouse')})")
    ax_bin.set_xlabel("Time relative to 1st infusion (s)")
    ax_bin.set_ylabel(_metric_label(group["signal_metric"]))
    ax_bin.set_title(f"Fixed {params.bin_s:g} s bins")
    if time_range is not None and len(bc):
        bs_clean = np.where(np.isfinite(bs), bs, 0.0)
        _apply_time_range_to_axes([ax_bin], time_range, [(bc, bm), (bc, bm - bs_clean), (bc, bm + bs_clean)])
    elif time_range is not None:
        ax_bin.set_xlim(time_range)
    ax_bin.legend(loc="upper right", fontsize=8, framealpha=0.85)

    pre_vals = np.asarray([u["pre_mean"] for u in group["units"]], dtype=float)
    post_vals = np.asarray([u["post_mean"] for u in group["units"]], dtype=float)
    for u, pre_v, post_v in zip(group["units"], pre_vals, post_vals):
        if np.isfinite(pre_v) and np.isfinite(post_v):
            line, = ax_pp.plot([0, 1], [pre_v, post_v], color=col, alpha=0.5, marker="o", markersize=5)
            tag_unit_line(line, f"Mouse: {u['mouse_id']} (PRE={pre_v:.2f}, POST={post_v:.2f})")
    means = [float(np.nanmean(pre_vals)) if np.any(np.isfinite(pre_vals)) else np.nan,
             float(np.nanmean(post_vals)) if np.any(np.isfinite(post_vals)) else np.nan]
    sems = [
        float(np.nanstd(pre_vals, ddof=1) / np.sqrt(np.count_nonzero(np.isfinite(pre_vals))))
        if np.count_nonzero(np.isfinite(pre_vals)) > 1 else np.nan,
        float(np.nanstd(post_vals, ddof=1) / np.sqrt(np.count_nonzero(np.isfinite(post_vals))))
        if np.count_nonzero(np.isfinite(post_vals)) > 1 else np.nan,
    ]
    ax_pp.errorbar([0, 1], means, yerr=sems, color="#222222", marker="s", markersize=6, linewidth=2.0, capsize=4)
    ax_pp.set_xticks([0, 1])
    ax_pp.set_xticklabels(["PRE", "POST"])
    ax_pp.set_ylabel(_metric_label(group["signal_metric"]))
    p_val = group["pre_post_stats"].get("p_value", np.nan)
    p_txt = f"Wilcoxon p={p_val:.3g}" if np.isfinite(p_val) else "n/a"
    ax_pp.set_title(f"PRE vs POST ({p_txt})")

    fig.suptitle(group["title"], fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig._preview_title = f"FP Bins & PRE/POST — {group['title']}"
    return prepare_figure(fig, "fp_group_bins", presets)


def fp_compare_figure(
    comparison: dict,
    params: FPAnalysisParameters,
    *,
    stat_bin_s: float = 5.0,
    time_range=None,
    presets=None,
) -> Figure:
    """Group comparison: overlaid Mean ± SEM above, flush p-value strip, Group A − Group B below."""
    fig = Figure(figsize=(10.0, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[4.2, 0.72, 3.6], width_ratios=[1.0, 0.04], hspace=0.05, wspace=0.05)
    try:
        engine = fig.get_layout_engine()
        if engine is not None:
            engine.set(h_pad=0.02, w_pad=0.03, hspace=0.02, wspace=0.02)
    except Exception:
        pass
    ax_top = fig.add_subplot(gs[0, 0])
    ax_bot = fig.add_subplot(gs[2, 0], sharex=ax_top)
    p_ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_top.tick_params(labelbottom=False)
    p_ax.tick_params(labelbottom=False)
    cax = fig.add_subplot(gs[:2, 1])
    draw_pvalue_colorbar(fig, cax)

    ga, gb = comparison["group_a"], comparison["group_b"]
    t = comparison["time_s"]
    ids_a = [(u["mouse_id"],) for u in ga["units"]]
    mat_a = np.asarray([u["trace"] for u in ga["units"]], float) if ga["units"] else np.zeros((0, len(ga["time_s"])))
    ids_b = [(u["mouse_id"],) for u in gb["units"]]
    mat_b = np.asarray([u["trace"] for u in gb["units"]], float) if gb["units"] else np.zeros((0, len(gb["time_s"])))
    binned = _binned_compare_stats_core(
        ga["time_s"], ids_a, mat_a, gb["time_s"], ids_b, mat_b, stat_bin_s,
        unit_type="mouse", anchor=0.0, x_range=time_range,
    )

    top_pairs = []
    for grp, col in ((ga, COMPARE_PALETTE[0]), (gb, COMPARE_PALETTE[1])):
        for u in grp["units"]:
            line, = ax_top.plot(grp["time_s"], u["trace"], color=col, alpha=0.25, linewidth=0.8)
            tag_unit_line(line, f"{grp['treatment']} | Mouse: {u['mouse_id']}", default_visible=False)
        mean, sem = grp["mean"], grp["sem"]
        lo = np.where(np.isfinite(sem), mean - sem, mean)
        hi = np.where(np.isfinite(sem), mean + sem, mean)
        ax_top.fill_between(grp["time_s"], lo, hi, color=col, alpha=0.2)
        ax_top.plot(grp["time_s"], mean, color=col, linewidth=2.0,
                    label=f"{grp['title']} ({format_sample_size(grp['mouse_count'], 'mouse')})")
        top_pairs.extend([(grp["time_s"], mean), (grp["time_s"], lo), (grp["time_s"], hi)])

    ax_top.axvline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    ax_top.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.9)
    ax_top.set_ylabel(_metric_label(comparison["signal_metric"]))
    sig_note = (f" | sig. bins (p<0.05): {binned['n_sig_05']}/{binned['n_valid']} ({binned['bin_width']:g} s)"
                if binned["n_valid"] else "")
    ax_top.set_title(f"Group Mean ± SEM Comparison{sig_note}")
    ax_top.legend(loc="upper right", fontsize=8, framealpha=0.85)

    draw_pvalue_strip(p_ax, binned["edges"], binned["p_values"], zero_line=True, zero_color="#555555")

    for u in comparison["unit_diffs"]:
        line, = ax_bot.plot(t, u["trace"], color="#5f3dc4", alpha=0.25, linewidth=0.8)
        tag_unit_line(line, f"Paired diff | Mouse: {u['mouse_id']}", default_visible=False)
    dm, ds = comparison["diff_mean"], comparison["diff_sem"]
    lo = np.where(np.isfinite(ds), dm - ds, dm)
    hi = np.where(np.isfinite(ds), dm + ds, dm)
    ax_bot.fill_between(t, lo, hi, color="#5f3dc4", alpha=0.22)
    mode_lbl = f"Paired within-mouse (n={len(comparison['shared_mice'])})" if comparison["paired"] else "Unpaired difference ± propagated SEM"
    ax_bot.plot(t, dm, color="#5f3dc4", linewidth=1.8, label=f"A − B ({mode_lbl})")
    ax_bot.axvline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    ax_bot.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.9)
    ax_bot.set_ylabel(f"Δ {_metric_label(comparison['signal_metric'])}")
    ax_bot.set_xlabel("Time relative to 1st infusion (s)")
    p_val = comparison["delta_stats"].get("p_value", np.nan)
    p_txt = f"{comparison['delta_stats']['test']} p={p_val:.3g}" if np.isfinite(p_val) else "p=n/a"
    ax_bot.set_title(f"Group A − Group B (POST − PRE change: {p_txt})")
    ax_bot.legend(loc="upper right", fontsize=8, framealpha=0.85)

    if time_range is not None:
        _apply_time_range_to_axes([ax_top], time_range, top_pairs)
        _apply_time_range_to_axes([ax_bot], time_range, [(t, dm), (t, lo), (t, hi)])

    fig._preview_title = f"FP Compare — {ga['title']} vs {gb['title']}"
    return prepare_figure(fig, "fp_compare", presets)


def fp_movement_figure(mov_group: dict, params: FPAnalysisParameters, *, time_range=None, presets=None) -> Figure:
    """Movement-aligned FP figure across PRE / POST or PRE / Early / Late stages."""
    periods = tuple(mov_group.get("periods_order")
                    or [p for p in ("pre", "post", "early", "late") if p in mov_group["periods"]])
    fig = Figure(figsize=(max(8.0, 3.7 * len(periods)), 4.3))
    axes = fig.subplots(1, len(periods), sharex=True, sharey=True, squeeze=False).ravel()
    t = mov_group["rel_time_s"]
    col = COLOR_PALETTE.get(mov_group["fp_color"], "#1c7585")

    for ax, period in zip(axes, periods):
        pdata = mov_group["periods"][period]
        ax.axvline(0.0, color="#a64a40", linestyle="--", linewidth=0.9)
        ax.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.8)
        for u in pdata["units"]:
            line, = ax.plot(t, u["mean"], color=col, alpha=0.35, linewidth=0.9)
            tag_unit_line(line, f"Mouse: {u['mouse_id']} ({u['event_count']} events)")
        if pdata["mouse_count"] > 0:
            m, s = pdata["mean"], pdata["sem"]
            lo = np.where(np.isfinite(s), m - s, m)
            hi = np.where(np.isfinite(s), m + s, m)
            ax.fill_between(t, lo, hi, color=col, alpha=0.22)
            ax.plot(t, m, color=col, linewidth=2.0, label=format_sample_size(pdata["mouse_count"], "mouse"))
            ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
        ax.set_title(pdata["label"])
        ax.set_xlabel("Time from movement onset (s)")
    axes[0].set_ylabel(f"Baseline-subtracted {_metric_label(mov_group['signal_metric'])}")
    if time_range is not None:
        pairs = []
        for period in periods:
            pdata = mov_group["periods"][period]
            if pdata["mouse_count"] > 0:
                m, s = pdata["mean"], pdata["sem"]
                lo = np.where(np.isfinite(s), m - s, m)
                hi = np.where(np.isfinite(s), m + s, m)
                pairs.extend([(t, m), (t, lo), (t, hi)])
        _apply_time_range_to_axes(axes, time_range, pairs)
    fig.suptitle(mov_group["title"], fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig._preview_title = f"FP Movement — {mov_group['title']}"
    return prepare_figure(fig, "fp_movement", presets)


def fp_dual_channel_figure(dual: dict, params: FPAnalysisParameters, *, presets=None) -> Figure:
    """2-row dual-channel figure: simultaneous Red vs Green above, PRE/POST lagged xcorr below."""
    fig = Figure(figsize=(9.5, 6.2))
    ax_top, ax_bot = fig.subplots(2, 1)
    t = dual["time_s"]
    red, green = dual["red"], dual["green"]

    ax_top.axvline(0.0, color="#555555", linestyle="--", linewidth=1.0)
    ax_top.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.9)
    ax_top.plot(t, dual["red_values"], color=COLOR_PALETTE["red"], linewidth=1.1, alpha=0.9,
                label=f"Red: {red['virus']} ({red['fp_region']})")
    ax_top.plot(t, dual["green_values"], color=COLOR_PALETTE["green"], linewidth=1.1, alpha=0.85,
                label=f"Green: {green['virus']} ({green['fp_region']})")
    ax_top.set_ylabel(_metric_label(dual["signal_metric"]))
    ax_top.set_xlabel("Time relative to 1st infusion (s)")
    ax_top.set_title(f"Simultaneous Red vs. Green (Full-session peak r={dual['peak_r_all']:.3f} at lag {dual['peak_lag_all_s']:+.2f} s)")
    ax_top.legend(loc="upper right", fontsize=8.5, framealpha=0.85)

    lags = dual["lags_s"]
    ax_bot.axvline(0.0, color="#868e96", linestyle="--", linewidth=0.9)
    ax_bot.axhline(0.0, color="#868e96", linestyle=":", linewidth=0.9)
    ax_bot.plot(lags, dual["xcorr_all"], color="#343a40", linewidth=1.4, label=f"Full (peak r={dual['peak_r_all']:.3f})")
    if np.any(np.isfinite(dual["xcorr_pre"])):
        ax_bot.plot(lags, dual["xcorr_pre"], color="#1c7585", linewidth=1.3,
                    label=f"PRE (peak r={dual['peak_r_pre']:.3f}, lag={dual['peak_lag_pre_s']:+.2f} s)")
    if np.any(np.isfinite(dual["xcorr_post"])):
        ax_bot.plot(lags, dual["xcorr_post"], color="#ad4057", linewidth=1.3,
                    label=f"POST (peak r={dual['peak_r_post']:.3f}, lag={dual['peak_lag_post_s']:+.2f} s)")
    ax_bot.set_xlabel("Lag (Red relative to Green, s)")
    ax_bot.set_ylabel("Normalized cross-correlation (r)")
    ax_bot.legend(loc="upper right", fontsize=8, framealpha=0.85)

    fig.suptitle(dual["title"], fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig._preview_title = f"FP Dual Channel — {dual['title']}"
    return prepare_figure(fig, "fp_dual", presets)


def save_fp_group_results(
    result: dict,
    output_root: str | Path,
    save_figures: bool = True,
    cancel: Callable[[], bool] = lambda: False,
    log: Callable[[str], None] = lambda _: None,
    *,
    save_ai: bool = False,
) -> Path:
    params = FPAnalysisParameters(**result["parameters"])
    run_dir = reserve_run(Path(output_root) / "Infusion_Group" / "Fiber_Photometry")
    log(f"Saving Fiber Photometry group run to {run_dir}")

    summary_rows = []
    for rec in result["records"]:
        check_cancel(cancel)
        b = rec["bleach"]
        meta = rec["metadata"]
        summary_rows.append(dict(
            mouse_id=meta["mouse_id"],
            recording_date=meta["recording_date"],
            session_id=meta["session_id"],
            fp_color=rec["fp_color"],
            virus=rec["virus"],
            fp_region=rec["fp_region"],
            treatment=meta["treatment"],
            dose_mg_kg=meta["dose_mg_kg"],
            bleach_model=params.bleach_model,
            fit_start_s=b["fit_start_s"],
            fit_end_s=b["fit_end_s"],
            fit_rmse=b["fit_rmse"],
            fit_r2=b["fit_r2"],
            fit_params_json=json.dumps(b["fit_params"]),
            pre_mean=rec["pre_mean"],
            post_mean=rec["post_mean"],
            delta_mean=rec["delta_mean"],
            post_peak=rec["post_peak"],
            post_auc=rec["post_auc"],
            warnings=b["message"],
        ))
    with (run_dir / "fp_sessions_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        cols = list(summary_rows[0].keys()) if summary_rows else ["mouse_id"]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(summary_rows)

    group_rows = []
    for grp in result["groups"]:
        for u in grp["units"]:
            group_rows.append(dict(
                group=grp["title"], fp_color=grp["fp_color"], virus=grp["virus"],
                fp_region=grp["fp_region"], treatment=grp["treatment"], dose_mg_kg=grp["dose_mg_kg"],
                mouse_id=u["mouse_id"], session_count=u["session_count"],
                pre_mean=u["pre_mean"], post_mean=u["post_mean"], delta_mean=u["delta_mean"],
                post_peak=u["post_peak"], post_auc=u["post_auc"],
            ))
    if group_rows:
        with (run_dir / "fp_group_mouse_summary.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(group_rows[0].keys()))
            w.writeheader()
            w.writerows(group_rows)

    with h5py.File(run_dir / "fp_group_results.h5", "w") as handle:
        handle.attrs["schema_version"] = "infusion_fp_group_v1"
        _write_node(handle, "parameters", result["parameters"])
        _write_node(handle, "methods", result["methods"])
        grp_node = handle.create_group("groups")
        for idx, grp in enumerate(result["groups"]):
            node = grp_node.create_group(f"group_{idx:03d}")
            for k in ("title", "fp_color", "virus", "fp_region", "treatment", "dose_mg_kg",
                      "signal_metric", "output_hz", "time_s", "mean", "sem", "n_mice",
                      "bin_centers_s", "bin_mean", "bin_sem", "bin_n", "mouse_count", "session_count"):
                _write_node(node, k, grp[k])

    if save_figures:
        presets = result.get("display_settings", {}).get("figure_layouts", {})
        fig_dir = run_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        for idx, rec in enumerate(result["records"]):
            check_cancel(cancel)
            fig = fp_individual_figure(rec, params, presets=presets)
            name = safe_component(f"indiv_{idx:02d}_{rec['metadata']['mouse_id']}_{rec['metadata']['session_id']}_{rec['fp_color']}", "figure")
            _save_fig_multi(fig, fig_dir, name, save_ai=save_ai)
            fig.clear()
        for idx, grp in enumerate(result["groups"]):
            check_cancel(cancel)
            base = safe_component(f"group_{idx:02d}_{grp['fp_color']}_{grp['fp_region']}_{grp['treatment']}", "figure")
            fig_tc = fp_group_timecourse_figure(grp, params, presets=presets)
            _save_fig_multi(fig_tc, fig_dir, base + "_timecourse", save_ai=save_ai)
            fig_tc.clear()
            fig_bins = fp_group_bins_figure(grp, params, presets=presets)
            _save_fig_multi(fig_bins, fig_dir, base + "_bins", save_ai=save_ai)
            fig_bins.clear()
        for idx, mgrp in enumerate(result["movement_groups"]):
            check_cancel(cancel)
            fig_m = fp_movement_figure(mgrp, params, presets=presets)
            name = safe_component(f"movement_{idx:02d}_{mgrp['fp_color']}_{mgrp['movement_type']}_{mgrp['treatment']}", "figure")
            _save_fig_multi(fig_m, fig_dir, name, save_ai=save_ai)
            fig_m.clear()
        for idx, dual in enumerate(result["dual_channels"]):
            check_cancel(cancel)
            fig_d = fp_dual_channel_figure(dual, params, presets=presets)
            name = safe_component(f"dual_{idx:02d}_{dual['metadata']['mouse_id']}_{dual['metadata']['session_id']}", "figure")
            _save_fig_multi(fig_d, fig_dir, name, save_ai=save_ai)
            fig_d.clear()

    atomic_json(run_dir / "complete.json", dict(
        schema_version="infusion_fp_group_v1",
        records=len(result["records"]),
        groups=len(result["groups"]),
        movement_groups=len(result["movement_groups"]),
        dual_channels=len(result["dual_channels"]),
    ))
    return run_dir

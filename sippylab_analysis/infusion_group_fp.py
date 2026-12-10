"""Fiber photometry group analysis, comparisons, movement alignment, and dual-channel correlation."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import trapezoid
from scipy.stats import mannwhitneyu, wilcoxon

from .infusion_dataset import get_session, load_dataset, load_sessions_slice
from .infusion_group_cache import session_revision_key

_DEFAULT_LOAD_DATASET = load_dataset
from .infusion_fp import (
    BLEACH_MODEL_DESCRIPTIONS,
    BLEACH_MODEL_LABELS,
    BASELINE_WINDOW_MODES,
    canonical_fp_region,
    fit_fp_bleach,
    interp_masked,
)
from .infusion_group_identity import trial_fields
from .infusion_group_membership import GroupExclusions, is_explicit_none_value
from .infusion_group_movement import (
    MOVEMENT_PERIODS,
    MOVEMENT_TYPES,
    MovementGroupParameters,
    MovementParameters,
    detect_recording,
    movement_period_labels,
    movement_periods,
    review_signature,
)
from .infusion_group_traces import check_source
from .infusion_signals import has_video
from .infusion_trimming import analysis_view
from .video_storage import check_cancel


SIGNAL_METRICS = (("dff", "ΔF/F₀ (%)"), ("z", "Z-score"))


@dataclass(frozen=True)
class FPAnalysisParameters:
    bleach_model: str = "exp2_offset"
    baseline_window: str = "auto_pre_infusion"
    baseline_start_s: float = 0.0
    baseline_end_s: float = 600.0
    pre_start_s: float = -60.0
    pre_end_s: float = 0.0
    post_start_s: float = 0.0
    post_end_s: float = 60.0
    signal_metric: str = "dff"
    smooth_s: float = 0.0
    bin_s: float = 10.0
    min_coverage: float = 0.8
    movement_pre_s: float = 1.0
    movement_post_s: float = 2.0
    movement_baseline_start_s: float = -1.0
    movement_baseline_end_s: float = -0.5
    xcorr_max_lag_s: float = 10.0

    def validate(self) -> None:
        if self.bleach_model not in BLEACH_MODEL_DESCRIPTIONS:
            raise ValueError(f"Unknown bleaching model: {self.bleach_model}")
        if self.baseline_window not in {k for k, _ in BASELINE_WINDOW_MODES}:
            raise ValueError(f"Unknown baseline window mode: {self.baseline_window}")
        if self.signal_metric not in {k for k, _ in SIGNAL_METRICS}:
            raise ValueError(f"Unknown FP display metric: {self.signal_metric}")
        nums = [
            self.baseline_start_s, self.baseline_end_s, self.pre_start_s, self.pre_end_s,
            self.post_start_s, self.post_end_s, self.smooth_s, self.bin_s, self.min_coverage,
            self.movement_pre_s, self.movement_post_s,
            self.movement_baseline_start_s, self.movement_baseline_end_s, self.xcorr_max_lag_s,
        ]
        if not np.all(np.isfinite(nums)):
            raise ValueError("FP analysis parameters must be finite.")
        if not self.pre_start_s < self.pre_end_s <= 0.0:
            raise ValueError("FP PRE window must satisfy start < end <= 0 s.")
        if not 0.0 <= self.post_start_s < self.post_end_s:
            raise ValueError("FP POST window must satisfy 0 <= start < end s.")
        if self.baseline_window == "manual" and not (0.0 <= self.baseline_start_s < self.baseline_end_s):
            raise ValueError("Manual baseline must satisfy 0 <= start < end s.")
        if not 0.0 <= self.smooth_s <= 600.0:
            raise ValueError("Smoothing window must be in [0, 600] s.")
        if self.bin_s <= 0.0:
            raise ValueError("Bin width must be positive.")
        if not 0.0 < self.min_coverage <= 1.0:
            raise ValueError("Minimum coverage must be in (0, 1].")
        if self.movement_pre_s <= 0.0 or self.movement_post_s <= 0.0:
            raise ValueError("Movement FP epoch pre/post extents must be positive.")
        if not -self.movement_pre_s <= self.movement_baseline_start_s < self.movement_baseline_end_s <= 0.0:
            raise ValueError("Movement FP baseline must lie within [-pre, 0] s.")
        if self.xcorr_max_lag_s <= 0.0:
            raise ValueError("Cross-correlation max lag must be positive.")


def _mean_finite(arrays) -> np.ndarray:
    matrix = np.asarray(arrays, dtype=float)
    if matrix.ndim == 1:
        return matrix.copy()
    if not len(matrix):
        return np.empty(0, dtype=float)
    finite = np.isfinite(matrix)
    counts = finite.sum(axis=0)
    sums = np.where(finite, matrix, 0.0).sum(axis=0)
    return np.divide(sums, counts, out=np.full(matrix.shape[1], np.nan, dtype=float), where=counts > 0)


def _mean_sem(arrays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrix = np.asarray(arrays, dtype=float)
    if not len(matrix):
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    finite = np.isfinite(matrix)
    counts = finite.sum(axis=0)
    mean = _mean_finite(matrix)
    sq = np.where(finite, (matrix - mean) ** 2, 0.0).sum(axis=0)
    sem = np.sqrt(np.divide(sq, counts * (counts - 1), out=np.full(matrix.shape[1], np.nan), where=counts > 1))
    return mean, sem, counts


def _scalar_window_mean(rel_time_s: np.ndarray, values: np.ndarray, bounds: tuple[float, float], min_coverage: float, rate_hz: float) -> float:
    start, stop = float(bounds[0]), float(bounds[1])
    expected = max(1.0, (stop - start) * float(rate_hz))
    mask = (rel_time_s >= start) & (rel_time_s < stop)
    finite = values[mask]
    finite = finite[np.isfinite(finite)]
    if not len(finite) or (len(finite) / expected) + 1e-12 < float(min_coverage):
        return float("nan")
    return float(np.mean(finite))


def _fixed_bins(rel_time_s: np.ndarray, values: np.ndarray, bin_s: float, min_coverage: float, rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    if not len(rel_time_s):
        return np.empty(0), np.empty(0)
    first_bin = int(np.floor(float(rel_time_s[0]) / bin_s))
    last_bin = int(np.floor(float(rel_time_s[-1]) / bin_s))
    edges = np.arange(first_bin, last_bin + 2, dtype=float) * bin_s
    centers = 0.5 * (edges[:-1] + edges[1:])
    means = np.full(len(centers), np.nan, dtype=float)
    expected = max(1.0, bin_s * float(rate_hz))
    for i in range(len(centers)):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (rel_time_s >= lo) & (rel_time_s < hi)
        vals = values[in_bin]
        vals = vals[np.isfinite(vals)]
        if len(vals) and (len(vals) / expected) + 1e-12 >= float(min_coverage):
            means[i] = float(np.mean(vals))
    return centers, means


def _paired_or_unpaired_stats(a_vals: np.ndarray, b_vals: np.ndarray, paired: bool) -> dict:
    a = np.asarray(a_vals, dtype=float)
    b = np.asarray(b_vals, dtype=float)
    a_f = a[np.isfinite(a)]
    b_f = b[np.isfinite(b)]
    if paired:
        both = np.isfinite(a) & np.isfinite(b)
        n = int(both.sum())
        if n < 2:
            return dict(test="wilcoxon", n=n, p_value=np.nan)
        diff = a[both] - b[both]
        if np.allclose(diff, 0.0):
            return dict(test="wilcoxon", n=n, p_value=1.0)
        res = wilcoxon(a[both], b[both])
        return dict(test="wilcoxon", n=n, p_value=float(res.pvalue))
    if len(a_f) < 2 or len(b_f) < 2:
        return dict(test="mannwhitneyu", n_a=len(a_f), n_b=len(b_f), p_value=np.nan)
    res = mannwhitneyu(a_f, b_f, alternative="two-sided")
    return dict(test="mannwhitneyu", n_a=len(a_f), n_b=len(b_f), p_value=float(res.pvalue))


def _session_fp_record(session: dict, row: dict, params: FPAnalysisParameters, cancel=lambda: False) -> list[dict]:
    cancel = cancel or (lambda: False)
    view = analysis_view(session)
    fp_data = view.get("fiber_photometry")
    if not fp_data or not fp_data.get("channels"):
        return []
    onsets = np.asarray(session["infusions"]["measured_WS"]["onset_s"], dtype=float)
    offsets = np.asarray(session["infusions"]["measured_WS"]["offset_s"], dtype=float)
    first_infusion_s = float(onsets[0]) if len(onsets) else None
    last_offset_s = float(offsets[-1]) if len(offsets) else None
    intervals_s = np.column_stack((onsets, offsets)) if len(onsets) else np.empty((0, 2), dtype=float)

    records = []
    for color, ch in fp_data["channels"].items():
        check_cancel(cancel)
        times = np.asarray(ch["time_s"], dtype=float)
        env = np.asarray(ch["envelope"], dtype=float)
        output_hz = float(ch["output_hz"])
        duration_s = float(len(times) / output_hz)
        edge_margin_s = float(ch.get("edge_margin_s", 3.0 / float(ch.get("lowpass_hz", 10.0))))
        bleach = fit_fp_bleach(
            times,
            env,
            duration_s,
            edge_margin_s,
            output_hz,
            first_infusion_s,
            model=params.bleach_model,
            baseline_window=params.baseline_window,
            baseline_start_s=params.baseline_start_s,
            baseline_end_s=params.baseline_end_s,
            pre_window_s=(params.pre_start_s, params.pre_end_s),
            smooth_s=params.smooth_s,
            cancel=cancel,
        )
        time_origin_s = first_infusion_s if first_infusion_s is not None else 0.0
        rel_time_s = times - time_origin_s
        values = bleach["z_score"] if params.signal_metric == "z" else bleach["dff"]
        smoothed = bleach["smoothed_z"] if params.signal_metric == "z" else bleach["smoothed_dff"]
        bin_centers, bin_means = _fixed_bins(rel_time_s, values, params.bin_s, params.min_coverage, output_hz)
        if first_infusion_s is not None:
            pre_mean = _scalar_window_mean(rel_time_s, values, (params.pre_start_s, params.pre_end_s), params.min_coverage, output_hz)
            post_rel_shift = (last_offset_s - first_infusion_s) if last_offset_s is not None else 0.0
            post_bounds = (post_rel_shift + params.post_start_s, post_rel_shift + params.post_end_s)
            post_mean = _scalar_window_mean(rel_time_s, values, post_bounds, params.min_coverage, output_hz)
            post_mask = (rel_time_s >= post_bounds[0]) & (rel_time_s < post_bounds[1]) & np.isfinite(values)
            post_peak = float(np.max(values[post_mask])) if np.any(post_mask) else float("nan")
            post_auc = float(trapezoid(values[post_mask], rel_time_s[post_mask])) if np.count_nonzero(post_mask) >= 2 else float("nan")
        else:
            pre_mean = post_mean = post_peak = post_auc = float("nan")

        virus = str(ch["virus"]).strip()
        region = canonical_fp_region(ch["brain_region"])
        records.append(dict(
            metadata=dict(row, **trial_fields(row)),
            fp_color=color,
            virus=virus,
            fp_region=region,
            output_hz=output_hz,
            duration_s=duration_s,
            edge_margin_s=edge_margin_s,
            first_infusion_s=first_infusion_s,
            time_origin_s=time_origin_s,
            infusion_intervals_s=intervals_s,
            rel_infusion_intervals_s=intervals_s - time_origin_s if len(intervals_s) else intervals_s,
            rel_time_s=rel_time_s,
            values=values,
            smoothed_values=smoothed,
            bleach=bleach,
            bin_centers_s=bin_centers,
            bin_means=bin_means,
            pre_mean=pre_mean,
            post_mean=post_mean,
            delta_mean=(post_mean - pre_mean) if np.isfinite(pre_mean) and np.isfinite(post_mean) else float("nan"),
            post_peak=post_peak,
            post_auc=post_auc,
            channel=int(ch["channel"]),
            carrier_hz=float(ch["carrier_hz"]),
            lowpass_hz=float(ch["lowpass_hz"]),
        ))
    return records


def build_fp_groups(records: list[dict], params: FPAnalysisParameters, exclusions: GroupExclusions | None = None) -> list[dict]:
    exclusions = GroupExclusions.from_value(exclusions)
    grouped = defaultdict(list)
    for rec in records:
        meta = rec["metadata"]
        if str(meta["mouse_id"]) in exclusions.excluded_mouse_ids:
            continue
        if is_explicit_none_value(meta.get("treatment")) or is_explicit_none_value(rec["fp_region"]):
            continue
        key = (
            rec["fp_color"],
            rec["virus"],
            rec["fp_region"],
            str(meta["treatment"]),
            format(float(meta["dose_mg_kg"]), "g"),
        )
        grouped[key].append(rec)

    groups = []
    for key, members in sorted(grouped.items()):
        color, virus, region, treatment, dose = key
        by_mouse = defaultdict(list)
        for rec in members:
            by_mouse[str(rec["metadata"]["mouse_id"])].append(rec)

        rate = min(float(r["output_hz"]) for r in members)
        t_min = min(float(r["rel_time_s"][0]) for r in members)
        t_max = max(float(r["rel_time_s"][-1]) for r in members)
        n_start = int(np.ceil(t_min * rate - 1e-9))
        n_end = int(np.floor(t_max * rate + 1e-9))
        grid = np.arange(n_start, n_end + 1, dtype=float) / rate

        bin_grid = sorted({float(b) for r in members for b in r["bin_centers_s"]})
        bin_grid_arr = np.asarray(bin_grid, dtype=float)

        mouse_units = []
        for mouse_id, m_recs in sorted(by_mouse.items()):
            trace_rows = [interp_masked(grid, r["rel_time_s"], r["values"]) for r in m_recs]
            mouse_trace = _mean_finite(trace_rows)

            bin_rows = []
            for r in m_recs:
                row_b = np.full(len(bin_grid_arr), np.nan, dtype=float)
                if len(r["bin_centers_s"]):
                    idx = np.searchsorted(bin_grid_arr, r["bin_centers_s"])
                    valid_idx = (idx < len(bin_grid_arr)) & np.isclose(bin_grid_arr[np.minimum(idx, len(bin_grid_arr) - 1)], r["bin_centers_s"])
                    row_b[idx[valid_idx]] = r["bin_means"][valid_idx]
                bin_rows.append(row_b)
            mouse_bins = _mean_finite(bin_rows) if len(bin_grid_arr) else np.empty(0, dtype=float)

            pre_vals = [r["pre_mean"] for r in m_recs if np.isfinite(r["pre_mean"])]
            post_vals = [r["post_mean"] for r in m_recs if np.isfinite(r["post_mean"])]
            delta_vals = [r["delta_mean"] for r in m_recs if np.isfinite(r["delta_mean"])]
            peak_vals = [r["post_peak"] for r in m_recs if np.isfinite(r["post_peak"])]
            auc_vals = [r["post_auc"] for r in m_recs if np.isfinite(r["post_auc"])]

            mouse_units.append(dict(
                mouse_id=mouse_id,
                unit=[mouse_id],
                session_count=len(m_recs),
                sessions=[r["metadata"]["session_id"] for r in m_recs],
                trace=mouse_trace,
                bins=mouse_bins,
                pre_mean=float(np.mean(pre_vals)) if pre_vals else float("nan"),
                post_mean=float(np.mean(post_vals)) if post_vals else float("nan"),
                delta_mean=float(np.mean(delta_vals)) if delta_vals else float("nan"),
                post_peak=float(np.mean(peak_vals)) if peak_vals else float("nan"),
                post_auc=float(np.mean(auc_vals)) if auc_vals else float("nan"),
            ))

        mean, sem, n_mice = _mean_sem([u["trace"] for u in mouse_units])
        bin_mean, bin_sem, bin_n = _mean_sem([u["bins"] for u in mouse_units]) if len(bin_grid_arr) else (np.empty(0), np.empty(0), np.empty(0, dtype=int))
        pre_arr = np.asarray([u["pre_mean"] for u in mouse_units], dtype=float)
        post_arr = np.asarray([u["post_mean"] for u in mouse_units], dtype=float)
        pre_post_stats = _paired_or_unpaired_stats(post_arr, pre_arr, paired=True)

        title = f"{color.upper()} ({virus}) | {region} | {treatment} {dose} mg/kg"
        groups.append(dict(
            key=key,
            title=title,
            fp_color=color,
            virus=virus,
            fp_region=region,
            treatment=treatment,
            dose_mg_kg=dose,
            signal_metric=params.signal_metric,
            output_hz=rate,
            time_s=grid,
            mean=mean,
            sem=sem,
            n_mice=n_mice,
            bin_centers_s=bin_grid_arr,
            bin_mean=bin_mean,
            bin_sem=bin_sem,
            bin_n=bin_n,
            mouse_count=len(mouse_units),
            session_count=len(members),
            units=mouse_units,
            pre_post_stats=pre_post_stats,
        ))
    return groups


def compare_fp_groups(group_a: dict, group_b: dict, params: FPAnalysisParameters) -> dict:
    """Compare two FP groups (A vs B) and compute A - B difference trace & scalar tests."""
    grid_a, grid_b = group_a["time_s"], group_b["time_s"]
    overlap_start = max(float(grid_a[0]), float(grid_b[0]))
    overlap_end = min(float(grid_a[-1]), float(grid_b[-1]))
    if overlap_end <= overlap_start:
        raise ValueError("Selected FP groups do not overlap in time.")
    rate = min(float(group_a["output_hz"]), float(group_b["output_hz"]))
    n_start = int(np.ceil(overlap_start * rate - 1e-9))
    n_end = int(np.floor(overlap_end * rate + 1e-9))
    grid = np.arange(n_start, n_end + 1, dtype=float) / rate

    map_a = {u["mouse_id"]: interp_masked(grid, grid_a, u["trace"]) for u in group_a["units"]}
    map_b = {u["mouse_id"]: interp_masked(grid, grid_b, u["trace"]) for u in group_b["units"]}
    shared_mice = sorted(set(map_a) & set(map_b))

    if len(shared_mice) >= 2:
        paired = True
        diffs = [map_a[m] - map_b[m] for m in shared_mice]
        diff_mean, diff_sem, diff_n = _mean_sem(diffs)
        unit_diffs = [dict(mouse_id=m, trace=d) for m, d in zip(shared_mice, diffs)]
        delta_a = np.asarray([next(u["delta_mean"] for u in group_a["units"] if u["mouse_id"] == m) for m in shared_mice])
        delta_b = np.asarray([next(u["delta_mean"] for u in group_b["units"] if u["mouse_id"] == m) for m in shared_mice])
        delta_stats = _paired_or_unpaired_stats(delta_a, delta_b, paired=True)
    else:
        paired = False
        mean_a = interp_masked(grid, grid_a, group_a["mean"])
        mean_b = interp_masked(grid, grid_b, group_b["mean"])
        sem_a = interp_masked(grid, grid_a, group_a["sem"])
        sem_b = interp_masked(grid, grid_b, group_b["sem"])
        diff_mean = mean_a - mean_b
        diff_sem = np.sqrt(sem_a ** 2 + sem_b ** 2)
        diff_n = np.minimum(
            np.round(interp_masked(grid, grid_a, group_a["n_mice"].astype(float))).astype(int),
            np.round(interp_masked(grid, grid_b, group_b["n_mice"].astype(float))).astype(int),
        )
        unit_diffs = []
        delta_a = np.asarray([u["delta_mean"] for u in group_a["units"]], dtype=float)
        delta_b = np.asarray([u["delta_mean"] for u in group_b["units"]], dtype=float)
        delta_stats = _paired_or_unpaired_stats(delta_a, delta_b, paired=False)

    return dict(
        group_a=group_a,
        group_b=group_b,
        paired=paired,
        shared_mice=shared_mice,
        time_s=grid,
        diff_mean=diff_mean,
        diff_sem=diff_sem,
        diff_n=diff_n,
        unit_diffs=unit_diffs,
        delta_stats=delta_stats,
        signal_metric=params.signal_metric,
    )


def _extract_movement_fp_epochs(
    rec: dict,
    mov_detect: dict,
    params: FPAnalysisParameters,
    mov_group_params: MovementGroupParameters,
) -> dict:
    onsets_s = rec["infusion_intervals_s"][:, 0] if len(rec["infusion_intervals_s"]) else np.empty(0)
    offsets_s = rec["infusion_intervals_s"][:, 1] if len(rec["infusion_intervals_s"]) else np.empty(0)
    first_onset = float(onsets_s[0]) if len(onsets_s) else None
    final_offset = float(offsets_s[-1]) if len(offsets_s) else None

    rate = float(rec["output_hz"])
    n_pre = int(round(params.movement_pre_s * rate))
    n_post = int(round(params.movement_post_s * rate))
    rel_epoch = np.arange(-n_pre, n_post + 1, dtype=float) / rate
    ws_times = rec["bleach"]["time_s"]
    values = rec["values"]
    base_mask = (rel_epoch >= params.movement_baseline_start_s) & (rel_epoch <= params.movement_baseline_end_s)

    active_periods = movement_periods(mov_group_params)
    early_lo = float(mov_group_params.early_start_min) * 60.0
    early_hi = float(mov_group_params.early_end_min) * 60.0
    late_lo = float(mov_group_params.late_start_min) * 60.0
    late_hi = float(mov_group_params.late_end_min) * 60.0 if mov_group_params.late_end_min is not None else np.inf

    out = {}
    for mtype in MOVEMENT_TYPES:
        idx_arr = mov_detect["onsets"][mtype]
        event_times = mov_detect["time_s"][idx_arr]
        by_period = {p: [] for p in active_periods}
        for when in event_times:
            w = float(when)
            if first_onset is None or w < first_onset:
                period = "pre"
            elif final_offset is not None and w >= final_offset:
                if mov_group_params.post_mode == "post":
                    period = "post"
                else:
                    after = w - final_offset
                    if early_lo <= after < early_hi:
                        period = "early"
                    elif late_lo <= after < late_hi:
                        period = "late"
                    else:
                        continue
            else:
                continue
            sample_t = w + rel_epoch
            if sample_t[0] < ws_times[0] + rec["edge_margin_s"] or sample_t[-1] > ws_times[-1] - rec["edge_margin_s"]:
                continue
            ep = interp_masked(sample_t, ws_times, values)
            if not np.all(np.isfinite(ep)):
                continue
            ep = ep - float(np.mean(ep[base_mask]))
            by_period[period].append(ep)
        out[mtype] = by_period
    return dict(rel_time_s=rel_epoch, epochs=out)


def _build_fp_movement_groups(
    records: list[dict],
    mov_by_session: dict[tuple, dict],
    params: FPAnalysisParameters,
    mov_group_params: MovementGroupParameters,
    exclusions: GroupExclusions,
) -> list[dict]:
    labels = movement_period_labels(mov_group_params)
    active_periods = movement_periods(mov_group_params)
    grouped = defaultdict(list)
    for rec in records:
        meta = rec["metadata"]
        skey = (meta["path"], meta["raw_cell_id"], meta["session_id"])
        if skey not in mov_by_session or str(meta["mouse_id"]) in exclusions.excluded_mouse_ids:
            continue
        if is_explicit_none_value(meta.get("treatment")) or is_explicit_none_value(rec["fp_region"]):
            continue
        key = (rec["fp_color"], rec["virus"], rec["fp_region"], str(meta["treatment"]), format(float(meta["dose_mg_kg"]), "g"))
        grouped[key].append((rec, mov_by_session[skey]))

    groups = []
    for key, pairs in sorted(grouped.items()):
        color, virus, region, treatment, dose = key
        for mtype in MOVEMENT_TYPES:
            rel_grid = pairs[0][1]["rel_time_s"]
            by_mouse = defaultdict(lambda: {p: [] for p in active_periods})
            for rec, mov_data in pairs:
                ep_data = _extract_movement_fp_epochs(rec, mov_data, params, mov_group_params)
                mouse = str(rec["metadata"]["mouse_id"])
                for p in active_periods:
                    by_mouse[mouse][p].extend(ep_data["epochs"][mtype][p])
            periods_out = {}
            for p in active_periods:
                mouse_units = []
                for mouse, p_map in sorted(by_mouse.items()):
                    eps = p_map[p]
                    if len(eps) < int(mov_group_params.min_events_per_unit_period):
                        continue
                    mouse_units.append(dict(
                        mouse_id=mouse,
                        event_count=len(eps),
                        mean=np.mean(eps, axis=0),
                    ))
                mean, sem, n = _mean_sem([u["mean"] for u in mouse_units])
                periods_out[p] = dict(
                    label=labels[p],
                    mean=mean,
                    sem=sem,
                    n_mice=n,
                    mouse_count=len(mouse_units),
                    units=mouse_units,
                )
            if any(periods_out[p]["mouse_count"] > 0 for p in active_periods):
                groups.append(dict(
                    fp_color=color,
                    virus=virus,
                    fp_region=region,
                    treatment=treatment,
                    dose_mg_kg=dose,
                    movement_type=mtype,
                    title=f"{color.upper()} ({virus}) | {region} | {treatment} {dose} mg/kg | {mtype}",
                    rel_time_s=rel_grid,
                    periods=periods_out,
                    periods_order=list(active_periods),
                    post_mode=mov_group_params.post_mode,
                    signal_metric=params.signal_metric,
                ))
    return groups


def _lagged_xcorr(x: np.ndarray, y: np.ndarray, rate_hz: float, max_lag_s: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    valid = np.isfinite(x) & np.isfinite(y)
    max_steps = max(1, int(round(max_lag_s * rate_hz)))
    lags = np.arange(-max_steps, max_steps + 1, dtype=int)
    lags_s = lags / float(rate_hz)
    r = np.full(len(lags), np.nan, dtype=float)
    if np.count_nonzero(valid) < 10:
        return lags_s, r, float("nan"), float("nan")
    for k_idx, lag in enumerate(lags):
        if lag < 0:
            xs, ys = x[-lag:], y[:len(y) + lag]
        elif lag > 0:
            xs, ys = x[:len(x) - lag], y[lag:]
        else:
            xs, ys = x, y
        mask = np.isfinite(xs) & np.isfinite(ys)
        if np.count_nonzero(mask) < 10:
            continue
        xv, yv = xs[mask] - np.mean(xs[mask]), ys[mask] - np.mean(ys[mask])
        denom = float(np.sqrt(np.dot(xv, xv) * np.dot(yv, yv)))
        if denom > 1e-24:
            r[k_idx] = float(np.dot(xv, yv) / denom)
    if np.any(np.isfinite(r)):
        best_idx = int(np.nanargmax(np.abs(r)))
        return lags_s, r, float(lags_s[best_idx]), float(r[best_idx])
    return lags_s, r, float("nan"), float("nan")


def analyze_fp_dual_channel(records: list[dict], params: FPAnalysisParameters) -> list[dict]:
    by_session = defaultdict(dict)
    for rec in records:
        meta = rec["metadata"]
        skey = (meta["path"], meta["raw_cell_id"], meta["session_id"])
        by_session[skey][rec["fp_color"]] = rec

    dual = []
    for skey, pair in sorted(by_session.items()):
        if "red" not in pair or "green" not in pair:
            continue
        red, green = pair["red"], pair["green"]
        rate = min(float(red["output_hz"]), float(green["output_hz"]))
        t0 = max(float(red["rel_time_s"][0]), float(green["rel_time_s"][0]))
        t1 = min(float(red["rel_time_s"][-1]), float(green["rel_time_s"][-1]))
        if t1 <= t0:
            continue
        n0, n1 = int(np.ceil(t0 * rate - 1e-9)), int(np.floor(t1 * rate + 1e-9))
        grid = np.arange(n0, n1 + 1, dtype=float) / rate
        r_vals = interp_masked(grid, red["rel_time_s"], red["values"])
        g_vals = interp_masked(grid, green["rel_time_s"], green["values"])

        lags_all, corr_all, lag_all, peak_all = _lagged_xcorr(r_vals, g_vals, rate, params.xcorr_max_lag_s)
        pre_mask = (grid >= params.pre_start_s) & (grid < params.pre_end_s)
        if red["first_infusion_s"] is not None:
            shift = (float(red["infusion_intervals_s"][-1, 1]) - red["first_infusion_s"]) if len(red["infusion_intervals_s"]) else 0.0
            post_mask = (grid >= shift + params.post_start_s) & (grid < shift + params.post_end_s)
        else:
            post_mask = np.zeros_like(grid, dtype=bool)
        _, corr_pre, lag_pre, peak_pre = _lagged_xcorr(r_vals[pre_mask], g_vals[pre_mask], rate, params.xcorr_max_lag_s)
        _, corr_post, lag_post, peak_post = _lagged_xcorr(r_vals[post_mask], g_vals[post_mask], rate, params.xcorr_max_lag_s)

        meta = red["metadata"]
        dual.append(dict(
            metadata=meta,
            title=f"{meta['mouse_id']} | {meta['session_id']} | {red['virus']} vs {green['virus']}",
            red=red,
            green=green,
            time_s=grid,
            red_values=r_vals,
            green_values=g_vals,
            lags_s=lags_all,
            xcorr_all=corr_all,
            xcorr_pre=corr_pre,
            xcorr_post=corr_post,
            peak_lag_all_s=lag_all,
            peak_r_all=peak_all,
            peak_lag_pre_s=lag_pre,
            peak_r_pre=peak_pre,
            peak_lag_post_s=lag_post,
            peak_r_post=peak_post,
            signal_metric=params.signal_metric,
        ))
    return dual


def analyze_fp_datasets(
    rows: list[dict],
    parameters: FPAnalysisParameters | None = None,
    *,
    group_exclusions: GroupExclusions | None = None,
    movement_parameters: MovementParameters | None = None,
    movement_group_parameters: MovementGroupParameters | None = None,
    log: Callable[[str], None] = lambda _: None,
    cancel: Callable[[], bool] = lambda: False,
    cache=None,
) -> dict:
    cancel = cancel or (lambda: False)
    params = parameters or FPAnalysisParameters()
    params.validate()
    mov_params = movement_parameters or MovementParameters()
    mov_params.validate()
    mov_group_params = movement_group_parameters or MovementGroupParameters()
    mov_group_params.validate()
    exclusions = GroupExclusions.from_value(group_exclusions)

    selected = [
        dict(r) for r in rows
        if r.get("include_fp") and not is_explicit_none_value(r.get("treatment"))
    ]
    if not selected:
        raise ValueError("Select at least one Fiber Photometry recording in Datasets.")

    by_path = defaultdict(list)
    for row in selected:
        by_path[row["path"]].append(row)

    records, skipped, mov_by_session = [], [], {}
    for path, file_rows in by_path.items():
        check_cancel(cancel)
        for row in file_rows:
            check_source(row)
        log(f"Loading Fiber Photometry data: {path}")
        if load_dataset is not _DEFAULT_LOAD_DATASET:
            dataset = load_dataset(path)
            session_by_row = {
                (row.get("raw_cell_id"), row["session_id"]): get_session(dataset, row["raw_cell_id"], row["session_id"])
                for row in file_rows
            }
            del dataset
        else:
            session_by_row = {}
            missing_rows = []
            for row in file_rows:
                row_key = (row.get("raw_cell_id"), row["session_id"])
                if cache is not None:
                    cached = cache.get(cache.sessions, ("slice", "fp", session_revision_key(row)))
                    if cached is not None:
                        session_by_row[row_key] = cached
                        continue
                missing_rows.append(row)
            if missing_rows:
                keys = [(r.get("raw_cell_id"), r["session_id"]) for r in missing_rows]
                dataset = load_sessions_slice(path, keys, sections="fp")
                for row in missing_rows:
                    row_key = (row.get("raw_cell_id"), row["session_id"])
                    sess = get_session(dataset, row["raw_cell_id"], row["session_id"])
                    session_by_row[row_key] = sess
                    if cache is not None:
                        cache.put(cache.sessions, ("slice", "fp", session_revision_key(row)), sess)
                del dataset
        for row in file_rows:
            check_cancel(cancel)
            session = session_by_row[(row.get("raw_cell_id"), row["session_id"])]
            try:
                recs = _session_fp_record(session, row, params, cancel)
                records.extend(recs)
                if has_video(session):
                    try:
                        mov = detect_recording(session, mov_params)
                        mov["rel_time_s"] = np.arange(-int(round(params.movement_pre_s * recs[0]["output_hz"])),
                                                      int(round(params.movement_post_s * recs[0]["output_hz"])) + 1,
                                                      dtype=float) / recs[0]["output_hz"]
                        mov_by_session[(row["path"], row["raw_cell_id"], row["session_id"])] = mov
                    except Exception as exc:
                        log(f"Movement FP alignment skipped for {row['session_id']}: {exc}")
            except ValueError as err:
                log(f"FP skipped ({row['session_id']}): {err}")
                skipped.append(dict(metadata=dict(row), signal="fp", reason=str(err)))
        session_by_row.clear()

    if not records:
        raise ValueError("No valid Fiber Photometry sessions could be analyzed with the current settings.")

    groups = build_fp_groups(records, params, exclusions)
    movement_groups = _build_fp_movement_groups(records, mov_by_session, params, mov_group_params, exclusions)
    dual_channels = analyze_fp_dual_channel(records, params)
    return dict(
        analysis_category="fp",
        parameters=asdict(params),
        movement_parameters=asdict(mov_params),
        movement_group_parameters=asdict(mov_group_params),
        group_exclusions=asdict(exclusions),
        records=records,
        skipped=skipped,
        groups=groups,
        movement_groups=movement_groups,
        dual_channels=dual_channels,
        methods=dict(
            demodulation="Quadrature lock-in demodulation + 4th-order zero-phase Butterworth LP + rational polyphase resampling",
            bleach_model=BLEACH_MODEL_LABELS[params.bleach_model],
            bleach_description=BLEACH_MODEL_DESCRIPTIONS[params.bleach_model],
            grouping="Grouped by FP color, virus, FP brain region, treatment, and dose; repeat sessions averaged within mouse first, then Mean ± SEM across mice.",
        ),
    )

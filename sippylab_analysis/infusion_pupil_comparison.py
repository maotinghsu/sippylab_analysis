"""Paired mouse pupil z-score time courses: cocaine minus saline."""
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import wilcoxon

from .infusion_figure_interactive import format_sample_size, format_unit_identity, tag_unit_line
from .infusion_figure_layout import prepare_figure, save_exact_figure, set_default_figure_font
from .infusion_group import validate_source_revisions
from .infusion_group_membership import GroupExclusions
from .infusion_group_pupil import load_pupil_dynamics
from .infusion_group_traces import check_source
from .infusion_pupil_cleanup import PupilCleanupParameters
from .video_storage import check_cancel, reserve_run


@dataclass(frozen=True)
class PupilComparisonParameters:
    cocaine_dose_mg_kg: float
    saline_dose_mg_kg: float
    interval_s: float = 1.
    min_coverage: float = .8

    def validate(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError('Pupil comparison settings must be finite')
        if min(self.cocaine_dose_mg_kg, self.saline_dose_mg_kg) < 0:
            raise ValueError('Treatment doses must be nonnegative')
        if self.interval_s <= 0 or not 0 < self.min_coverage <= 1:
            raise ValueError('Bin width must be positive and coverage must be in (0, 1]')
        return self


def treatment(row):
    return str(row.get('treatment', '')).strip().casefold()


def eligible_recording(row):
    return (treatment(row) in {'cocaine', 'saline'}
            and row.get('has_measured_infusion', True)
            and row.get('baseline_reference', {}).get('role') != 'followup')


def validate_pairs(pairs, parameters):
    parameters.validate()
    mice, selected = set(), []
    for pair in pairs:
        if not pair.get('included', True):
            continue
        mouse = str(pair['mouse_id'])
        if mouse in mice:
            raise ValueError(f'{mouse}: select only one cocaine/saline pair for these doses')
        mice.add(mouse)
        for side in ('cocaine', 'saline'):
            row = pair.get(side)
            if row is None:
                raise ValueError(f'{mouse}: choose one {side} recording or uncheck Include')
            if str(row['mouse_id']) != mouse or treatment(row) != side:
                raise ValueError(f'{mouse}: both recordings must belong to this mouse and the correct treatment')
            if float(row['dose_mg_kg']) != getattr(parameters, side+'_dose_mg_kg'):
                raise ValueError(f'{mouse}: {side} recording does not match the selected dose')
            if not eligible_recording(row):
                raise ValueError(f'{mouse}: {side} requires its own measured infusion onset')
            selected.append(dict(row, include_vm=False, include_lfp=False, include_ramp=False, include_movement=True))
    if not selected:
        raise ValueError('Select at least one complete cocaine/saline mouse pair')
    validate_source_revisions(selected)
    return selected


def pupil_bins(data, indices, parameters):
    """Finite sample means, with capped native-frame exposure for coverage.

    Means use samples in half-open bins. Coverage uses the same frame-centred,
    nominal-step-capped exposure convention as movement analysis. Bins must be
    fully inside the recorded timestamp range and cannot intersect QC/camera gaps.
    """
    parameters.validate()
    times, values = np.asarray(data['time_s'], float), np.asarray(data['pupil_z'], float)
    n = len(indices)
    result = dict(mean_z=np.full(n, np.nan), coverage=np.zeros(n), valid_duration_s=np.zeros(n),
                  valid_samples=np.zeros(n, int), interpolated_samples=np.zeros(n, int), reason=['']*n)
    if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        result['reason'] = ['Insufficient or invalid camera timestamps']*n
        return result
    nominal = float(np.median(np.diff(times)))
    middle = (times[:-1]+times[1:])/2
    left = np.maximum(np.r_[times[0], middle], times-nominal/2)
    right = np.minimum(np.r_[middle, times[-1]], times+nominal/2)
    valid = np.isfinite(values)
    filled = np.asarray(data.get('interpolated_pupil_z', np.zeros(len(times), bool)), bool)
    gaps = np.flatnonzero(data['gaps'])
    protected = [(times[i-1], times[i]) for i in gaps if i > 0]
    protected.extend(data.get('exclusion_intervals_s', []))
    for j, index in enumerate(indices):
        start, end = index*parameters.interval_s, (index+1)*parameters.interval_s
        lo, hi = np.searchsorted(times, np.asarray([start, end])-1e-9, side='left')
        finite = values[lo:hi][valid[lo:hi]]
        result['valid_samples'][j] = len(finite)
        result['interpolated_samples'][j] = np.count_nonzero(filled[lo:hi] & valid[lo:hi])
        a, b = np.searchsorted(times, [start-nominal/2, end+nominal/2])
        widths = np.maximum(0., np.minimum(right[a:b], end)-np.maximum(left[a:b], start))
        seconds = min(parameters.interval_s, float(np.sum(widths[valid[a:b]])))
        result['valid_duration_s'][j] = seconds
        result['coverage'][j] = seconds/parameters.interval_s
        if start < times[0]-1e-9 or end > times[-1]+1e-9:
            reason = 'Incomplete bin at recording boundary'
        elif any(start < stop and end > first for first, stop in protected):
            reason = 'Bin intersects a camera gap or pupil QC exclusion'
        elif not len(finite) or result['coverage'][j]+1e-9 < parameters.min_coverage:
            reason = 'Insufficient valid pupil z-score coverage'
        else:
            reason = ''
            result['mean_z'][j] = float(np.mean(finite))
        result['reason'][j] = reason
    return result


def analyze_pupil_pairs(pairs, parameters, group_exclusions=None, cancel=lambda: False, log=lambda text: None):
    """Read selected saved traces only; no movement approvals or video required."""
    pairs = deepcopy(pairs)
    selected = validate_pairs(pairs, parameters)
    exclusions = GroupExclusions.from_value(group_exclusions)
    results = []
    for pair in pairs:
        check_cancel(cancel)
        mouse = str(pair['mouse_id'])
        item = dict(mouse_id=mouse, included=pair.get('included', True),
                    group_included=pair.get('included', True) and mouse not in exclusions.excluded_mouse_ids,
                    group_reason='Mouse excluded from groups' if mouse in exclusions.excluded_mouse_ids else '',
                    sources={s: pair.get(s) for s in ('cocaine', 'saline')}, reason='', bins=None)
        if not item['included']:
            item.update(reason='Pair unchecked', group_reason='Pair unchecked')
            results.append(item)
            continue
        log(f'Pupil comparison: {mouse}')
        data = {}
        for side in ('cocaine', 'saline'):
            check_cancel(cancel)
            cleanup = PupilCleanupParameters(**pair.get('cleanup', {}).get(side, {}))
            data[side] = load_pupil_dynamics(pair[side], cancel, cleanup)
        item['cleanup'] = {s: data[s]['parameters'] for s in data}
        item['cleanup_outcomes'] = {s: data[s]['outcomes'] for s in data}
        if any(data[s].get('measured_onset_s') is None or not np.isfinite(data[s]['measured_onset_s']) for s in data):
            item['reason'] = 'Both recordings require a measured infusion onset'
        elif any(len(data[s]['time_s']) < 2 for s in data):
            item['reason'] = 'Insufficient camera samples'
        else:
            start = min(data[s]['time_s'][0] for s in data)
            end = max(data[s]['time_s'][-1] for s in data)
            indices = np.arange(int(np.floor(start/parameters.interval_s+1e-9)),
                                int(np.ceil(end/parameters.interval_s-1e-9)), dtype=int)
            bins = dict(index=indices, start_s=indices*parameters.interval_s,
                        end_s=(indices+1)*parameters.interval_s,
                        time_s=(indices+.5)*parameters.interval_s)
            for side in data:
                bins[side] = pupil_bins(data[side], indices, parameters)
            bins['difference_z'] = bins['cocaine']['mean_z']-bins['saline']['mean_z']
            bins['paired_valid'] = np.isfinite(bins['difference_z'])
            item['bins'] = bins
            item['measured_onset_s'] = {s: data[s]['measured_onset_s'] for s in data}
            item['infusion_intervals_s'] = {s: data[s]['infusion_intervals_s'] for s in data}
            if not bins['paired_valid'].any():
                item['reason'] = 'No complete matching bins with eligible pupil z-scores'
        results.append(item)
    for row in selected:
        check_source(row)
    check_cancel(cancel)
    return dict(schema='infusion_pupil_comparison_v1', parameters=asdict(parameters), selection=pairs,
                excluded_mouse_ids=list(exclusions.excluded_mouse_ids), pairs=results,
                group=group_pupil_pairs(results, parameters.interval_s))


def group_pupil_pairs(pairs, interval_s):
    usable = [pair for pair in pairs if pair['group_included'] and pair['bins'] is not None]
    observed = [pair['bins']['index'] for pair in usable if len(pair['bins']['index'])]
    indices = np.arange(min(i[0] for i in observed), max(i[-1] for i in observed)+1) if observed else np.array([], int)
    matrix = np.full((len(usable), len(indices)), np.nan)
    for i, pair in enumerate(usable):
        bins = pair['bins']
        matrix[i, np.searchsorted(indices, bins['index'])] = bins['difference_z']
    count = np.sum(np.isfinite(matrix), axis=0)
    mean = np.divide(np.nansum(matrix, axis=0), count, out=np.full(len(indices), np.nan), where=count > 0)
    variance = np.divide(np.nansum((matrix-mean)**2, axis=0), count-1,
                         out=np.full(len(indices), np.nan), where=count > 1)
    sem = np.sqrt(np.divide(variance, count, out=np.full(len(indices), np.nan), where=count > 1))
    p_values = np.full(len(indices), np.nan)
    for j in range(len(indices)):
        col = matrix[:, j]
        finite_col = col[np.isfinite(col)]
        if len(finite_col) >= 2:
            p_values[j] = 1. if np.all(finite_col == 0) else float(wilcoxon(finite_col, alternative='two-sided').pvalue)
    time_s = (indices+.5)*interval_s
    post_mask = time_s >= 0.
    post_unit_means = np.asarray([
        float(np.nanmean(row[post_mask])) if post_mask.any() and np.isfinite(row[post_mask]).any() else np.nan
        for row in matrix
    ], float)
    valid_post = post_unit_means[np.isfinite(post_unit_means)]
    post_stat, post_p, post_status = np.nan, np.nan, 'Insufficient paired mice (need at least 2)'
    if len(valid_post) >= 2:
        if np.all(valid_post == 0):
            post_stat, post_p, post_status = 0., 1., 'All paired differences are zero'
        else:
            test_res = wilcoxon(valid_post, alternative='two-sided')
            post_stat, post_p, post_status = float(test_res.statistic), float(test_res.pvalue), 'ok'
    return dict(index=indices, time_s=time_s, start_s=indices*interval_s,
                end_s=(indices+1)*interval_s, mean_difference_z=mean, sem_difference_z=sem,
                n_mice=count, p_value=p_values, post_statistic=post_stat, post_p_value=post_p,
                post_test_status=post_status, test='Two-sided paired Wilcoxon signed-rank',
                mouse_ids=[pair['mouse_id'] for pair in usable], differences_z=matrix)


def comparison_figure(result, mouse_id=None, *, time_range=None):
    from .infusion_group_plots import draw_pvalue_colorbar, draw_pvalue_strip
    p = result['parameters']
    fig = Figure(figsize=(11, 7), constrained_layout=True)
    title = f"Cocaine {p['cocaine_dose_mg_kg']:g} − Saline {p['saline_dose_mg_kg']:g} mg/kg | {p['interval_s']:g} s bins"
    if mouse_id is None:
        gs = fig.add_gridspec(3, 2, height_ratios=[4.2, 0.72, 1.2], width_ratios=[1.0, 0.04], hspace=0.05, wspace=0.05)
        try:
            engine = fig.get_layout_engine()
            if engine is not None:
                engine.set(h_pad=0.02, w_pad=0.03, hspace=0.02, wspace=0.02)
        except Exception:
            pass
        ax = fig.add_subplot(gs[0, 0])
        counts = fig.add_subplot(gs[2, 0], sharex=ax)
        p_ax = fig.add_subplot(gs[1, 0], sharex=ax)
        ax.tick_params(labelbottom=False)
        p_ax.tick_params(labelbottom=False)
        cax = fig.add_subplot(gs[:2, 1])
        draw_pvalue_colorbar(fig, cax)
        group = result['group']
        pair_by_mouse = {pair['mouse_id']: pair for pair in result.get('pairs', ())}
        for mouse, values in zip(group['mouse_ids'], group['differences_z']):
            u_line, = ax.plot(group['time_s'], values, alpha=.35, linewidth=.8)
            sources = pair_by_mouse.get(mouse, {}).get('sources') or {}
            coc = sources.get('cocaine', {}).get('session_id', '')
            sal = sources.get('saline', {}).get('session_id', '')
            extra = f"Cocaine: {coc} | Saline: {sal}" if (coc or sal) else None
            tag_unit_line(u_line, format_unit_identity(mouse, 'mouse', extra=extra),
                          individual=True, default_visible=False)
        n_valid_mice = (int(np.sum(np.isfinite(group['differences_z']).any(axis=1)))
                        if len(group['mouse_ids']) and np.ndim(group['differences_z']) == 2 else 0)
        sample_text = format_sample_size(n_valid_mice, 'mouse')
        ax.plot(group['time_s'], group['mean_difference_z'], color='black', linewidth=2,
                label=f'Mouse mean ± SEM ({sample_text})')
        ax.fill_between(group['time_s'], group['mean_difference_z']-group['sem_difference_z'],
                        group['mean_difference_z']+group['sem_difference_z'], color='black', alpha=.15)
        t_arr = np.asarray(group['time_s'], float)
        mean_arr = np.asarray(group['mean_difference_z'], float)
        sem_arr = np.asarray(group['sem_difference_z'], float)
        sem_clean = np.where(np.isfinite(sem_arr), sem_arr, 0.0)
        if time_range is not None:
            t_lo, t_hi = float(time_range[0]), float(time_range[1])
            t_mask = np.isfinite(t_arr) & (t_arr >= t_lo - 1e-9) & (t_arr <= t_hi + 1e-9)
            bounds_vals = np.r_[mean_arr[t_mask], (mean_arr - sem_clean)[t_mask], (mean_arr + sem_clean)[t_mask]]
        else:
            bounds_vals = np.r_[mean_arr, mean_arr - sem_clean, mean_arr + sem_clean]
        bounds_vals = bounds_vals[np.isfinite(bounds_vals)]
        if bounds_vals.size:
            lo, hi = float(np.min(bounds_vals)), float(np.max(bounds_vals))
            span = hi - lo
            pad = 0.05 * span if span > 0 else max(0.1 * abs(lo), 0.1)
            ax.set_ylim(lo - pad, hi + pad)
        if len(group['start_s']):
            edges = np.r_[np.asarray(group['start_s'], float), float(group['end_s'][-1])]
            draw_pvalue_strip(p_ax, edges, group['p_value'], zero_line=True, zero_color='.6')
        else:
            draw_pvalue_strip(p_ax, np.array([], float), np.array([], float), zero_line=True, zero_color='.6')
        counts.step(group['time_s'], group['n_mice'], where='mid', color='black')
        counts.set(ylabel='N mice', ylim=(0, max(1, int(np.max(group['n_mice'], initial=0)))+.5))
        if time_range is not None:
            ax.set_xlim(float(time_range[0]), float(time_range[1]))
        from matplotlib.ticker import MaxNLocator
        counts.yaxis.set_major_locator(MaxNLocator(integer=True))
        if not np.any(group['n_mice']):
            ax.text(.5, .5, 'No eligible paired mouse bins', transform=ax.transAxes, ha='center')
        post_p = group.get('post_p_value', np.nan)
        stat_note = (f"Two-sided paired Wilcoxon (post-onset mean): p={post_p:.4g}"
                     if np.isfinite(post_p) else group.get('post_test_status', ''))
        fig.suptitle(title+'\nEqual mouse weights; positive = higher standardized pupil size under cocaine'
                     +(f' | {stat_note}' if stat_note else ''))
    else:
        pair = next(pair for pair in result['pairs'] if pair['mouse_id'] == mouse_id)
        top, ax = fig.subplots(2, 1, sharex=True)
        bins = pair['bins']
        if bins is not None:
            for side, color in (('cocaine', '#c94b42'), ('saline', '#377eb8')):
                top.plot(bins['time_s'], bins[side]['mean_z'], label=side.title(), color=color)
            ax.plot(bins['time_s'], bins['difference_z'], color='black', label='Cocaine − Saline')
        top.set_ylabel('Saved pupil z-score')
        if bins is not None:
            top.legend()
        if pair['reason']:
            ax.text(.5, .5, pair['reason'], transform=ax.transAxes, ha='center', wrap=True)
        fig.suptitle(mouse_id+' | '+title+('\n'+pair['group_reason'] if pair['group_reason'] else ''))
        if time_range is not None:
            ax.set_xlim(float(time_range[0]), float(time_range[1]))
        counts = ax
    ax.axhline(0, color='.5', linestyle='--', linewidth=.8)
    ax.set_ylabel('Pupil z-score difference\nCocaine − Saline')
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize='small')
    counts.set_xlabel('Seconds from first measured infusion onset')
    for axis in fig.axes:
        if getattr(axis, '_is_pvalue_strip', False) or getattr(axis, '_is_pvalue_colorbar', False):
            continue
        axis.axvline(0, color='.6', linestyle=':', linewidth=.8)
        for line in axis.lines:
            line.get_path().should_simplify = False
    fig._preview_sources = [row for pair in result['pairs'] if pair['included'] for row in pair['sources'].values()]
    fig._layout_family = 'pupil_pair_group' if mouse_id is None else 'pupil_pair_individual'
    fig._preview_title = title if mouse_id is None else mouse_id+' | '+title
    set_default_figure_font(fig)
    return fig


def validate_result_sources(result):
    for pair in result['pairs']:
        if pair['included']:
            for row in pair['sources'].values():
                check_source(row)


def save_pupil_comparison(result, output_root, save_figures=True, cancel=lambda: False, *, save_ai=False, figure_layouts=None):
    """New numbered output, source checks and completion marker last."""
    validate_result_sources(result)
    check_cancel(cancel)
    if save_figures and save_ai:
        from .infusion_illustrator import require_illustrator
        require_illustrator()
    folder = reserve_run(Path(output_root)/'Infusion_Group'/'Pupil_Comparison')
    records = []
    for pair in result['pairs']:
        bins = pair['bins']
        if bins is None:
            continue
        for i, when in enumerate(bins['time_s']):
            row = dict(mouse_id=pair['mouse_id'], group_included=pair['group_included'],
                       start_s=bins['start_s'][i], end_s=bins['end_s'][i], time_s=when,
                       difference_z=bins['difference_z'][i], paired_valid=bins['paired_valid'][i])
            for side in ('cocaine', 'saline'):
                row.update({side+'_'+key: values[i] for key, values in bins[side].items()})
            records.append(row)
    columns = ['mouse_id', 'group_included', 'start_s', 'end_s', 'time_s', 'difference_z', 'paired_valid']
    columns += [side+'_'+key for side in ('cocaine', 'saline') for key in
                ('mean_z', 'coverage', 'valid_duration_s', 'valid_samples', 'interpolated_samples', 'reason')]
    pd.DataFrame(records, columns=columns).to_csv(folder/'pupil_mouse_bins.csv', index=False)
    group = result['group']
    pd.DataFrame({key: group[key] for key in ('start_s', 'end_s', 'time_s', 'mean_difference_z',
                  'sem_difference_z', 'n_mice', 'p_value')}).to_csv(folder/'pupil_group_bins.csv', index=False)
    audit = {key: result[key] for key in ('schema', 'parameters', 'selection', 'excluded_mouse_ids')}
    audit['pairs'] = [{key: value for key, value in pair.items() if key != 'bins'} for pair in result['pairs']]
    audit.update(formula='cocaine_z - saline_z within mouse, then equal mouse mean',
                 normalization='saved per-recording baseline; no renormalization',
                 coverage='frame-centred exposure capped at median frame spacing; full bins only')
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f'Cannot serialize {type(value).__name__}')
    (folder/'pupil_pairing.json').write_text(json.dumps(audit, default=encode, indent=2), encoding='utf-8')
    if save_figures:
        for i, mouse in enumerate([None]+[p['mouse_id'] for p in result['pairs'] if p['included']]):
            check_cancel(cancel)
            fig = comparison_figure(result, mouse)
            try:
                family = 'pupil_pair_group' if mouse is None else 'pupil_pair_individual'
                prepare_figure(fig, family, figure_layouts)
                has_saved_layout = bool((figure_layouts or {}).get(fig._layout_key))
                export_dpi = getattr(fig, '_export_dpi', 150) if has_saved_layout else 150
                stem = 'group' if mouse is None else f'mouse_{i:03d}'
                for ext in (('png', 'svg', 'ai') if save_ai else ('png', 'svg')):
                    save_exact_figure(fig, folder/f'{stem}.{ext}', dpi=export_dpi)
            finally:
                fig.clear()
    check_cancel(cancel)
    validate_result_sources(result)
    (folder/'complete.json').write_text(json.dumps(dict(schema=result['schema'], complete=True)), encoding='utf-8')
    return folder

"""Group-only blink editing on saved pupil samples; source arrays stay immutable."""
from copy import deepcopy
from dataclasses import asdict, dataclass

import numpy as np

from .infusion_trimming import analysis_view, merged_ranges, native_inclusion_mask, plot_connections


@dataclass
class PupilCleanupParameters:
    enabled: bool = False
    pre_s: float = .1
    post_s: float = .2
    max_span_s: float = 1.
    # None means initialize from saved eye_closed. [] means no selected intervals.
    intervals: list | None = None

    def validate(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("Blink cleanup enabled must be true or false")
        if not np.isfinite([self.pre_s, self.post_s, self.max_span_s]).all():
            raise ValueError("Blink timing settings must be finite")
        if min(self.pre_s, self.post_s) < 0 or self.max_span_s <= 0:
            raise ValueError("Padding must be nonnegative and maximum span must be positive")
        if self.intervals is not None:
            if not isinstance(self.intervals, list):
                raise ValueError("Blink intervals must be a list")
            for row in self.intervals:
                if (not np.isfinite([row['start_s'], row['end_s']]).all()
                        or row['start_s'] >= row['end_s']):
                    raise ValueError("Each blink requires finite start < end in WS seconds")
                if row.get('source') not in {'detected', 'manual'} or not isinstance(row.get('enabled'), bool):
                    raise ValueError("Each blink requires a source and enabled flag")
        return self


def mask_runs(mask):
    changes = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def detected_blinks(metrics):
    times = np.asarray(metrics['ws_time_s'], float)
    gaps = np.asarray(metrics['acquisition_gap_before'], bool)
    closed = np.asarray(metrics['eye_closed'], bool)
    boundaries = np.r_[0, np.flatnonzero(gaps)[np.flatnonzero(gaps) > 0], len(times)]
    intervals = []
    for first, last in zip(boundaries[:-1], boundaries[1:]):
        for a, b in mask_runs(closed[first:last]):
            a, b = a + first, b + first
            end = times[b] if b < last else np.nextafter(times[b-1], np.inf)
            intervals.append(dict(start_s=float(times[a]), end_s=float(end),
                                  source='detected', enabled=True))
    return intervals


def clean_pupil(session, parameters=None):
    """Remove selected blinks and fill only bounded, continuous pupil intervals.

    Manual intervals explicitly mark missing samples as blink-related. Padding
    alone never makes an unrelated missing sample eligible for interpolation.
    The maximum span is the distance between the two interpolation anchors.
    """
    parameters = deepcopy(parameters or PupilCleanupParameters()).validate()
    metrics = analysis_view(session)['video_metrics']
    times = np.asarray(metrics['ws_time_s'], float).copy()
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Pupil WS timestamps must be finite and strictly increasing")
    gaps = np.asarray(metrics['acquisition_gap_before'], bool).copy()
    closed = np.asarray(metrics['eye_closed'], bool)
    ranges = merged_ranges(session.get('qc_exclusions', {}).get('intervals', []), 'pupil')
    coverage = np.asarray(metrics['in_ws_coverage'], bool) & native_inclusion_mask(times, ranges)
    connections = plot_connections(times, np.ones(len(times)), ranges)
    if len(times) > 1:
        connections[:-1] &= ~gaps[1:]
    if parameters.intervals is None:
        parameters.intervals = detected_blinks(metrics)
    removed, manual = np.zeros(len(times), bool), np.zeros(len(times), bool)
    effective = []
    if parameters.enabled:
        for row in parameters.intervals:
            if not row['enabled']:
                continue
            start, end = row['start_s'] - parameters.pre_s, row['end_s'] + parameters.post_s
            removed |= (times >= start) & (times < end)
            if row['source'] == 'manual':
                manual |= (times >= row['start_s']) & (times < row['end_s'])
            effective.append((start, end))
    result = dict(ws_time_s=times, gaps=gaps, connections=connections,
                  removed=removed, parameters=asdict(parameters), outcomes=[])
    for field in ('pupil_px', 'pupil_z'):
        original = np.asarray(metrics[field], float).copy() if field in metrics else np.full(len(times), np.nan)
        original[~coverage | closed] = np.nan
        cleaned = original.copy()
        cleaned[removed] = np.nan
        filled = np.zeros(len(times), bool)
        for first, last in mask_runs(removed):
            left, right = first - 1, last
            reason = ''
            if left < 0 or right >= len(times):
                reason = 'Missing boundary anchor'
            elif not coverage[left:right+1].all() or not connections[left:right].all():
                reason = 'Camera gap, coverage boundary or QC exclusion'
            elif not np.isfinite(original[[left, right]]).all():
                reason = 'Missing finite anchor'
            elif np.any(~np.isfinite(original[first:last]) & ~closed[first:last] & ~manual[first:last]):
                reason = 'Unrelated missing pupil samples'
            elif times[right] - times[left] > parameters.max_span_s + 1e-12:
                reason = 'Exceeds maximum interpolation span'
            if not reason:
                cleaned[first:last] = np.interp(times[first:last], times[[left, right]], original[[left, right]])
                filled[first:last] = True
            result['outcomes'].append(dict(field=field, start_s=float(times[first]),
                end_s=float(times[last-1]), samples=int(last-first),
                interpolated=not bool(reason), reason=reason))
        result[field] = cleaned
        result['original_' + field] = original
        result['interpolated_' + field] = filled
    result['effective_intervals_s'] = effective
    return result

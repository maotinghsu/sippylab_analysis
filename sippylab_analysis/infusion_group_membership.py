"""Derived region membership and group-only mouse/cell exclusions."""
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re

import numpy as np


def cell_identity(row):
    return tuple(str(row.get(key, "")) for key in ("mouse_id", "recording_date", "raw_cell_id"))


def lfp_identity(row):
    return tuple(str(row.get(key, "")).strip() for key in ("mouse_id", "treatment"))


@dataclass(frozen=True)
class FirstCharacterizationCriteria:
    require_ap_amplitude: bool = True
    min_ap_amplitude_mV: float = 25.0
    require_ap_threshold: bool = True
    max_ap_threshold_mV: float = -35.0
    require_total_resistance: bool = True
    min_total_resistance_MOhm: float = 50.0
    max_total_resistance_MOhm: float = 500.0

    def validate(self):
        if self.require_ap_amplitude and not np.isfinite(self.min_ap_amplitude_mV):
            raise ValueError("Minimum AP amplitude must be finite (mV)")
        if self.require_ap_threshold and not np.isfinite(self.max_ap_threshold_mV):
            raise ValueError("Maximum AP threshold must be finite (mV)")
        if self.require_total_resistance:
            if not (np.isfinite(self.min_total_resistance_MOhm) and np.isfinite(self.max_total_resistance_MOhm)):
                raise ValueError("Total resistance limits must be finite (MΩ)")
            if self.min_total_resistance_MOhm < 0 or self.min_total_resistance_MOhm > self.max_total_resistance_MOhm:
                raise ValueError("Total resistance range must satisfy 0 <= minimum <= maximum (MΩ)")


def _recording_clock(clock):
    values = np.asarray(clock if clock is not None else [], float).ravel()
    if len(values) != 6 or not np.isfinite(values).all():
        return None
    try:
        return datetime(*(int(v) for v in values[:5])) + timedelta(seconds=float(values[5]))
    except (ValueError, OverflowError):
        return None


def _recording_counter(recording_id):
    match = re.search(r"_(\d+)$", Path(str(recording_id)).stem)
    return int(match[1]) if match else None


def first_characterization_recording_id(recordings, char_props=None):
    """Identify the chronological first characterization recording for a cell."""
    names = list(recordings or ())
    if not names:
        return str((char_props or {}).get("rheobase_AP_properties", {}).get("recording_id") or "")
    if len(names) == 1:
        return str(names[0])
    clocks = {}
    for name in names:
        rec = recordings[name]
        raw_clock = rec.get("clock_at_run_start") if isinstance(rec, dict) else None
        clocks[name] = _recording_clock(raw_clock)
    if all(value is not None for value in clocks.values()):
        counters = {name: _recording_counter(name) for name in names}
        return str(min(names, key=lambda n: (clocks[n], counters[n] if counters[n] is not None else float("inf"), names.index(n))))
    counters = [_recording_counter(name) for name in names]
    if all(c is not None for c in counters) and len(set(counters)) == len(counters):
        return str(names[counters.index(min(counters))])
    saved_primary = str((char_props or {}).get("rheobase_AP_properties", {}).get("recording_id") or "")
    return saved_primary if saved_primary in names else str(names[0])


def evaluate_first_characterization(entry, criteria=None):
    """Evaluate one cell's first-characterization metrics against inclusion criteria."""
    criteria = criteria or FirstCharacterizationCriteria()
    criteria.validate()
    reasons = []
    if criteria.require_ap_amplitude:
        amp = float(entry.get("ap_amplitude_mV", np.nan))
        if not np.isfinite(amp):
            detail = str(entry.get("ap_reason") or "NaN")
            reasons.append(f"AP amplitude unavailable ({detail})")
        elif amp < criteria.min_ap_amplitude_mV:
            reasons.append(f"AP amplitude {amp:.3g} mV < {criteria.min_ap_amplitude_mV:g} mV")
    if criteria.require_ap_threshold:
        thr = float(entry.get("ap_threshold_mV", np.nan))
        if not np.isfinite(thr):
            detail = str(entry.get("ap_reason") or "NaN")
            reasons.append(f"AP threshold unavailable ({detail})")
        elif thr > criteria.max_ap_threshold_mV:
            reasons.append(f"AP threshold {thr:.3g} mV > {criteria.max_ap_threshold_mV:g} mV")
    if criteria.require_total_resistance:
        tot = float(entry.get("total_resistance_MOhm", np.nan))
        if not np.isfinite(tot):
            reasons.append("Total resistance unavailable (NaN)")
        elif not (criteria.min_total_resistance_MOhm <= tot <= criteria.max_total_resistance_MOhm):
            reasons.append(
                f"Total resistance {tot:.3g} MΩ outside "
                f"[{criteria.min_total_resistance_MOhm:g}, {criteria.max_total_resistance_MOhm:g}] MΩ"
            )
    return not reasons, reasons


def read_first_characterization_metrics(rows, log=lambda message: None, cancel=lambda: False):
    """Read saved first-characterization AP amplitude, AP threshold, and total resistance per cell."""
    import h5py
    from .infusion_dataset import SUPPORTED_SCHEMAS, _read_node
    from .infusion_group_traces import check_source
    from .infusion_intrinsic import characterization as run_characterization
    from .infusion_resistance import ensure_resistance
    from .video_storage import check_cancel

    by_cell = defaultdict(list)
    for row in rows:
        if row.get("raw_cell_id") is not None:
            by_cell[cell_identity(row)].append(row)
    selected_refs = {}
    for identity, candidates in sorted(by_cell.items()):
        active = [r for r in candidates if any(r.get("include_" + s) for s in ("vm", "lfp", "ramp", "movement"))]
        pool = active or candidates
        paths = list(dict.fromkeys(r["path"] for r in pool))
        if len(paths) > 1:
            raise ValueError(
                f"Select only one saved dataset revision for cell {' / '.join(identity)} before auto-excluding"
            )
        selected_refs[identity] = pool[0]

    by_path = defaultdict(list)
    for identity, ref in selected_refs.items():
        by_path[ref["path"]].append((identity, ref))

    entries = []
    for path, items in by_path.items():
        check_cancel(cancel)
        sample_ref = items[0][1]
        check_source(sample_ref)
        log(f"Inspecting 1st characterization metrics: {path}")
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("schema_version") not in SUPPORTED_SCHEMAS:
                raise ValueError(f"Not a supported infusion intermediate: {path}")
            for identity, ref in items:
                check_cancel(cancel)
                raw = str(ref["raw_cell_id"])
                cell_group = handle[f"cells/{raw}"]
                char_node = cell_group.get("intrinsic_properties/characterization")
                char_props = _read_node(char_node) if char_node is not None else {}
                rec_group = cell_group.get("characterization/recordings")
                rec_headers = {}
                if rec_group is not None:
                    for name in rec_group:
                        clock_node = rec_group[name].get("clock_at_run_start")
                        rec_headers[name] = dict(
                            clock_at_run_start=_read_node(clock_node) if clock_node is not None else []
                        )
                first_id = first_characterization_recording_id(rec_headers, char_props)
                per_rec = char_props.get("per_recording", {})
                if first_id and first_id in per_rec:
                    ap = per_rec[first_id].get("rheobase_AP_properties", {})
                elif (not first_id or len(rec_headers) <= 1
                      or str(char_props.get("rheobase_AP_properties", {}).get("recording_id") or "") == first_id):
                    ap = char_props.get("rheobase_AP_properties", {})
                elif rec_group is not None and first_id in rec_group:
                    meta = _read_node(cell_group["metadata"])
                    rec_data = _read_node(rec_group[first_id])
                    sweeps = {f"{first_id}__{s}": data for s, data in rec_data.get("sweeps", {}).items()}
                    recomputed = run_characterization(
                        sweeps, meta.get("cell_type", ""),
                        selected_current_pA=meta.get("selected_current_pA", -200),
                        peak_height_mV=meta.get("peak_height_mV"),
                        dvdt_threshold_mV_ms=meta.get("dvdt_threshold_mV_ms", 20.0),
                        ap_trough_window_ms=meta.get("ap_trough_window_ms", 15.0),
                    )
                    ap = recomputed.get("rheobase_AP_properties", {})
                else:
                    ap = {}

                res_node = cell_group.get("intrinsic_properties/resistance_analysis")
                res_props = _read_node(res_node) if res_node is not None else None
                total_r = np.nan
                if res_props and first_id and first_id in res_props.get("per_recording", {}):
                    total_r = float(res_props["per_recording"][first_id].get("total_MOhm", np.nan))
                elif res_props and len(rec_headers) <= 1 and "summary" in res_props:
                    total_r = float(res_props["summary"].get("total_MOhm", np.nan))
                elif rec_group is not None:
                    cell_dict = dict(
                        metadata=_read_node(cell_group["metadata"]),
                        characterization=_read_node(cell_group["characterization"]),
                        intrinsic_properties=dict(resistance_analysis=res_props) if res_props else {},
                    )
                    ensured, _ = ensure_resistance(cell_dict)
                    if first_id and first_id in ensured.get("per_recording", {}):
                        total_r = float(ensured["per_recording"][first_id].get("total_MOhm", np.nan))
                    elif len(rec_headers) <= 1:
                        total_r = float(ensured.get("summary", {}).get("total_MOhm", np.nan))

                entries.append(dict(
                    identity=identity,
                    mouse_id=identity[0],
                    recording_date=identity[1],
                    raw_cell_id=identity[2],
                    recording_id=first_id,
                    ap_amplitude_mV=float(ap.get("amplitude_mV_mean", np.nan)),
                    ap_threshold_mV=float(ap.get("threshold_vm_mV_mean", np.nan)),
                    total_resistance_MOhm=total_r,
                    ap_reason=str(ap.get("reason", "")),
                ))
        check_source(sample_ref)
    return sorted(entries, key=lambda item: item["identity"])


@dataclass(frozen=True)
class GroupExclusions:
    excluded_mouse_ids: tuple = ()
    excluded_cells: tuple = ()
    excluded_lfp: tuple = ()

    def __post_init__(self):
        mice = tuple(sorted({str(mouse) for mouse in self.excluded_mouse_ids}))
        cells = tuple(sorted({tuple(str(value) for value in cell) for cell in self.excluded_cells}))
        lfp = tuple(sorted({tuple(str(value).strip() for value in item) for item in self.excluded_lfp}))
        if any(len(cell) != 3 for cell in cells):
            raise ValueError("Excluded cells require mouse ID, recording date and raw cell ID")
        if any(len(item) != 2 or not all(item) for item in lfp):
            raise ValueError("Excluded LFP recordings require mouse ID and treatment")
        object.__setattr__(self, "excluded_mouse_ids", mice)
        object.__setattr__(self, "excluded_cells", cells)
        object.__setattr__(self, "excluded_lfp", lfp)

    @classmethod
    def from_value(cls, value=None):
        return value if isinstance(value, cls) else cls(**(value or {}))

    def reason(self, row, signal):
        if str(row["mouse_id"]) in self.excluded_mouse_ids:
            return "Mouse excluded from groups"
        if signal in {"vm", "ramp"} and cell_identity(row) in self.excluded_cells:
            return "Cell excluded from whole-cell groups"
        if signal == "lfp" and lfp_identity(row) in self.excluded_lfp:
            return "LFP excluded from LFP groups"
        return ""

    def includes(self, row, signal):
        return not self.reason(row, signal)


EXPLICIT_NONE_TOKENS = {"none", "null", "nan", "n/a", "na"}
NONE_GROUP_TOKENS = {"", *EXPLICIT_NONE_TOKENS}


def is_explicit_none_value(value):
    """Return True when a grouping field explicitly names a 'None' / absent label."""
    if value is None:
        return True
    return str(value).strip().casefold() in EXPLICIT_NONE_TOKENS


def is_none_group_value(value):
    """Return True when a grouping field is blank or explicitly 'None'."""
    if value is None:
        return True
    return str(value).strip().casefold() in NONE_GROUP_TOKENS


def has_valid_group_metadata(row, signal):
    """Return True when `row` defines a valid (non-None) group for `signal`."""
    if is_none_group_value(row.get("treatment")):
        return False
    if signal in {"vm", "ramp"}:
        return not (is_none_group_value(row.get("vm_region")) or is_none_group_value(row.get("cell_type")))
    if signal == "lfp":
        return not is_none_group_value(row.get("lfp_region"))
    return True


def group_regions(row, signal):
    """Keep the recorded region and add DS membership for whole-cell striatum."""
    region = str(row.get("vm_region" if signal == "ramp" else signal + "_region") or "").strip()
    if is_none_group_value(region):
        return ()
    return (region, "DS") if signal in {"vm", "ramp"} and region.upper() in {"DMS", "DLS"} else (region,)


def matches_group(row, group):
    signal = group["signal"]
    if not has_valid_group_metadata(row, signal):
        return False
    return (row["treatment"] == group["treatment"] and row["dose_mg_kg"] == group["dose_mg_kg"]
            and (signal == "rate" or group["region"] in group_regions(row, signal))
            and (signal not in {"vm", "ramp"} or row["cell_type"] == group["cell_type"]))


def exclusion_audit(rows, group_exclusions=None):
    exclusions = GroupExclusions.from_value(group_exclusions)
    audit = []
    for row in rows:
        signals = [signal for signal in ("vm", "lfp", "ramp") if row.get("include_" + signal)]
        if row.get("include_movement"):
            signals.extend(["rate", "lfp"])
            if row.get("raw_cell_id") is not None:
                signals.append("vm")
        for signal in dict.fromkeys(signals):
            reason = exclusions.reason(row, signal)
            if reason:
                audit.append(dict({key: row.get(key) for key in
                    ("path", "mouse_id", "recording_date", "raw_cell_id", "session_id", "treatment", "dose_mg_kg")},
                    signal=signal, reason=reason))
    return audit

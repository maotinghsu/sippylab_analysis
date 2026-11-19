"""Saved ramp measurements, with explicit initial and following comparisons."""
from collections import defaultdict
import json
import numpy as np
from .infusion_dataset import session_ramp
from .infusion_group_membership import GroupExclusions, group_regions, has_valid_group_metadata
from .infusion_group_ramp_exclusions import RampGroupExclusions, annotate_ramp_group


def row_identity(row):
    return (row["path"], row["raw_cell_id"], row["session_id"])


def minimum_sweeps(parameters):
    return max(parameters.ramp_min_accepted_sweeps, 3 if parameters.ramp_require_three else 1)


def _json_scalar(value):
    """HDF5 reloads metadata as NumPy scalars; keep exact integer identities."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def summarize_ramps(session, parameters):
    periods = {}
    minimum = minimum_sweeps(parameters)
    for period in ("pre", "post"):
        saved = session_ramp(session, period)
        sweeps = saved.get("sweeps", {})
        measurements = {}
        for key, sweep in sweeps.items():
            value = float(sweep.get("rheobase_pA", np.nan))
            if sweep.get("accepted") and np.isfinite(value):
                provenance = sweep.get("provenance", {})
                source = provenance.get("source", sweep.get("source"))
                # The saved acquisition identity survives renamed dictionary keys.
                identity = (json.dumps([source, provenance.get("sweep_id", key)],
                                       sort_keys=True, default=_json_scalar)
                            if source else "legacy|" + key)
                if identity in measurements and not np.isclose(measurements[identity], value, rtol=0, atol=1e-9):
                    raise ValueError("Conflicting saved measurements for the same ramp sweep")
                measurements[identity] = value
        count = len(measurements) if sweeps else int(saved.get("valid_count", 0))
        mean = float(np.mean(list(measurements.values()))) if measurements else (
            float(saved.get("mean_pA", np.nan)) if not sweeps else np.nan)
        expected = len(sweeps) if sweeps else int(saved.get("expected_count", 0))
        reason = ("Ramp not recorded" if saved["status"] != "recorded" else
                  "No accepted finite ramp mean" if not np.isfinite(mean) or count < 1 else
                  f"Requires at least {minimum} qualified sweeps" if count < minimum else "")
        periods[period] = dict(mean_pA=mean, valid_count=count, expected_count=expected,
            required_count=minimum, status=saved["status"], method=saved.get("method", ""),
            eligible=not reason, reason=reason, sweep_values=measurements)
    eligible = all(p["eligible"] for p in periods.values())
    return dict(periods=periods, pair=np.array([periods[p]["mean_pA"] for p in ("pre", "post")])
                if eligible else np.full(2, np.nan), minimum_sweeps=minimum,
                require_three=parameters.ramp_require_three,
                reason="; ".join(p.upper()+": "+d["reason"] for p, d in periods.items() if d["reason"]))


def _pooled(records, period, minimum, ramp_exclusions=None):
    values, legacy, seen = {}, [], set()
    for record in records:
        if ramp_exclusions is not None and ramp_exclusions.reason(record["metadata"], period):
            continue
        info = record["ramp"]["periods"][period]
        if info["status"] != "recorded":
            continue
        measured = info.get("sweep_values", {})
        if measured:
            for key, value in measured.items():
                if key in values and not np.isclose(values[key], value, rtol=0, atol=1e-9):
                    raise ValueError(f"Conflicting saved rheobase for the same ramp sweep: {key}")
                values[key] = value
        else:
            meta = record["metadata"]
            identity = (meta.get("source_recording_id") or meta["session_id"], period)
            if identity not in seen and info["valid_count"] > 0 and np.isfinite(info["mean_pA"]):
                legacy.append((info["mean_pA"], info["valid_count"]))
                seen.add(identity)
    count = len(values) + sum(n for _, n in legacy)
    total = sum(values.values()) + sum(value*n for value, n in legacy)
    return (total/count if count >= minimum else np.nan), count


def build_ramp_groups(records, group_exclusions=None, ramp_exclusions=None):
    from .infusion_group import paired_statistics
    exclusions = GroupExclusions.from_value(group_exclusions)
    ramp_exclusions = RampGroupExclusions.from_value(ramp_exclusions)
    records = [r for r in records if "ramp" in r]
    lookup = {row_identity(r["metadata"]): r for r in records}
    grouped = defaultdict(list)
    following = defaultdict(list)
    for record in records:
        meta = record["metadata"]
        link = meta.get("ramp_reference")
        saved_link = meta.get("baseline_reference", {})
        if link or saved_link.get("role") == "followup":
            reference_id = tuple(link) if link else (meta["path"], meta["raw_cell_id"], saved_link["session_id"])
            source = lookup.get(reference_id)
            if source is None:
                record["ramp"].update(comparison="following", ignored_pre=True, pair=np.full(2, np.nan))
                record["ramp"]["reason"] = "Select the original ramp reference for Following"
                annotate_ramp_group(record, None, exclusions, ramp_exclusions)
                continue
            fields = ("mouse_id", "recording_date", "raw_cell_id", "treatment", "dose_mg_kg", "vm_region", "cell_type")
            if any(meta.get(k) != source["metadata"].get(k) for k in fields):
                raise ValueError("Following ramps require the same mouse, date, neuron and condition as their reference")
            if source["metadata"].get("ramp_reference") or source["metadata"].get("baseline_reference", {}).get("role") == "followup":
                raise ValueError("Following ramps must reference an original infusion, not another Following recording")
            record["ramp"]["comparison"] = "following"
            record["ramp"]["ignored_pre"] = True
            original_pre = source["ramp"]["periods"]["pre"]
            later_post = record["ramp"]["periods"]["post"]
            record["ramp"]["pair"] = (np.array([original_pre["mean_pA"], later_post["mean_pA"]])
                if original_pre["eligible"] and later_post["eligible"] else np.full(2, np.nan))
            record["ramp"]["reference"] = list(reference_id)
            record["ramp"]["reason"] = "; ".join(label+": "+info["reason"] for label, info in
                (("Original PRE", original_pre), ("Following", later_post)) if info["reason"])
            following[reference_id].append(record)
        else:
            annotate_ramp_group(record, record, exclusions, ramp_exclusions)
            if exclusions.includes(meta, "ramp") and has_valid_group_metadata(meta, "ramp"):
                for region in group_regions(meta, "ramp"):
                    grouped[(meta["treatment"], meta["dose_mg_kg"], region, meta["cell_type"], "post", 0)].append((record, record))
    for reference_id, later in following.items():
        source = lookup[reference_id]
        later.sort(key=lambda r: (float(r["metadata"].get("baseline_reference", {}).get("elapsed_from_infusion_s", 0)),
                                  r["metadata"]["session_id"]))
        for ordinal, record in enumerate(later, 1):
            meta = source["metadata"]
            record["ramp"]["following_index"] = ordinal
            annotate_ramp_group(record, source, exclusions, ramp_exclusions)
            if (exclusions.includes(meta, "ramp") and exclusions.includes(record["metadata"], "ramp")
                    and has_valid_group_metadata(meta, "ramp")):
                for region in group_regions(meta, "ramp"):
                    grouped[(meta["treatment"], meta["dose_mg_kg"], region, meta["cell_type"], "following", ordinal)].append((source, record))
    groups = []
    for key, pairs in sorted(grouped.items()):
        cells = defaultdict(list)
        for source, later in pairs:
            meta = source["metadata"]
            cells[(meta["mouse_id"], meta["recording_date"], meta["raw_cell_id"])].append((source, later))
        units = []
        for cell, items in sorted(cells.items()):
            minimum = max(r["ramp"].get("minimum_sweeps", 1) for pair in items for r in pair)
            pre, pre_count = _pooled([a for a, _ in items], "pre", minimum, ramp_exclusions)
            post, post_count = _pooled([b for _, b in items], "post", minimum, ramp_exclusions)
            reasons = sorted({r["ramp"]["group_periods"][period]["reason"] for _, r in items
                              for period in ("pre", "post") if r["ramp"]["group_periods"][period]["excluded"]})
            for label, value, count in (("PRE", pre, pre_count), ("Following" if key[4] == "following" else "POST", post, post_count)):
                if not np.isfinite(value):
                    reasons.append(f"{label}: {count} included accepted sweeps; requires at least {minimum}")
            included_pairs = sum(not ramp_exclusions.reason(a["metadata"], "pre")
                                 and not ramp_exclusions.reason(b["metadata"], "post") for a, b in items)
            units.append(dict(unit=list(cell), mouse_id=cell[0], recordings=len(items),
                rheobase_pair=np.array([pre, post]), accepted_counts=[pre_count, post_count],
                required_count=minimum, eligibility_reasons=reasons,
                paired_recordings=dict(rheobase=included_pairs if np.isfinite([pre, post]).all() else 0),
                source_sessions=[a["metadata"]["session_id"] for a, _ in items],
                comparison_sessions=[b["metadata"]["session_id"] for _, b in items]))
        groups.append(dict(signal="ramp", treatment=key[0], dose_mg_kg=key[1], region=key[2], cell_type=key[3],
            comparison=key[4], following_index=key[5],
            period_labels=["Original PRE" if key[4] == "following" else "PRE",
                           f"Following {key[5]}" if key[4] == "following" else "POST"],
            unit_type="cell", units=units, mouse_count=len({u["mouse_id"] for u in units}),
            rheobase_statistics=paired_statistics([u["rheobase_pair"] for u in units])))
    return groups

"""Shared identities for infusion LFP trials, cells, and behavioral units."""
import json
import re
from pathlib import Path

import numpy as np
from .infusion_group_membership import GroupExclusions, has_valid_group_metadata, is_explicit_none_value


def trial_key(row):
    source = row.get("source_recording_id") or row["session_id"]
    return (str(row["mouse_id"]), str(row["recording_date"]), str(source))


def trial_fields(row):
    mouse, date, source = trial_key(row)
    neuron = row.get("raw_cell_id")
    if neuron is None:
        match = re.fullmatch(r"([^_]+)_(\d+)_(.+)", Path(source).stem)
        if match and match[1] == mouse:
            neuron = match[2]
    label = f"{mouse} | {date}"
    if neuron is not None:
        label += f" | neuron {neuron}"
    label += f" | {source}"
    return dict(trial_id=json.dumps([mouse, date, source], separators=(",", ":")),
                trial_label=label)


def group_unit(row, signal):
    if signal == "lfp":
        return trial_key(row)
    if signal == "vm":
        return (row["mouse_id"], row["recording_date"], row["raw_cell_id"])
    return (row["mouse_id"],)


def unit_type(signal):
    return "trial" if signal == "lfp" else "cell" if signal == "vm" else "mouse"


def select_lfp_trials(rows, group_exclusions=None):
    """Choose the earliest selected source trial, before any metric/QC gates."""
    from collections import defaultdict
    grouped = defaultdict(dict)
    exclusions = GroupExclusions.from_value(group_exclusions)
    for row in rows:
        if (not exclusions.includes(row, "lfp") or not row.get("include_lfp", True)
                or not has_valid_group_metadata(row, "lfp")
                or row.get("baseline_reference", {}).get("role") == "followup"):
            continue
        key = (str(row["mouse_id"]), str(row["treatment"]), format(float(row["dose_mg_kg"]), "g"))
        grouped[key].setdefault(trial_fields(row)["trial_id"], row)
    audit = []
    for key, candidates in sorted(grouped.items()):
        first_date = min(str(row["recording_date"]) for row in candidates.values())
        earliest = [row for row in candidates.values() if str(row["recording_date"]) == first_date]
        def counter(row):
            source = Path(str(row.get("source_recording_id") or row["session_id"])).stem
            match = re.search(r"_(\d+)$", source)
            return int(match[1]) if match else None
        if len(earliest) == 1:
            chosen, basis = earliest[0], "acquisition date"
        elif all(row.get("acquisition_start") for row in earliest):
            start = min(row["acquisition_start"] for row in earliest)
            tied = [row for row in earliest if row["acquisition_start"] == start]
            if len(tied) == 1:
                chosen, basis = tied[0], "acquisition timestamp"
            else:
                earliest = tied
                chosen = None
        else:
            chosen = None
        if chosen is None:
            counters = [counter(row) for row in earliest]
            if any(value is None for value in counters) or len(set(counters)) != len(counters):
                raise ValueError(f"Cannot determine the first LFP trial for {key[0]} / {key[1]} {key[2]} mg/kg "
                                 f"on {first_date}. Select only one candidate; acquisition timestamps or unique "
                                 "WaveSurfer recording counters are required.")
            chosen, basis = earliest[counters.index(min(counters))], "WaveSurfer recording counter"
        chosen_id = trial_fields(chosen)["trial_id"]
        for identity, row in sorted(candidates.items()):
            audit.append(dict(mouse_id=key[0], treatment=key[1], dose_mg_kg=key[2],
                recording_date=row["recording_date"], source_recording_id=trial_key(row)[2],
                **trial_fields(row), acquisition_start=row.get("acquisition_start", ""),
                included=identity == chosen_id, selected_trial_id=chosen_id, ordering_basis=basis,
                reason="First selected infusion trial" if identity == chosen_id else "Later trial; individual only"))
    return audit


def lfp_group_records(records, group_exclusions=None):
    """Retain the fixed first-trial cohort; direct callers use the same policy."""
    exclusions = GroupExclusions.from_value(group_exclusions)
    originals = [r for r in records if not r.get("linked_followup") and exclusions.includes(r["metadata"], "lfp")]
    if all("lfp_group_selected" in r["metadata"] for r in originals):
        return [r for r in originals if r["metadata"]["lfp_group_selected"]]
    candidates = [r["metadata"] for r in originals if r["metadata"].get("include_lfp", True)]
    selected = {row["trial_id"] for row in select_lfp_trials(candidates, exclusions) if row["included"]}
    return [r for r in originals if trial_fields(r["metadata"])["trial_id"] in selected]


def contributing_mice(units, finite):
    """Count distinct mice at each position of a unit-by-observation mask."""
    finite = np.asarray(finite, bool)
    mice = np.asarray([unit[0] for unit in units])
    return np.sum([finite[mice == mouse].any(axis=0) for mouse in np.unique(mice)], axis=0)


def resolve_lfp_regions(rows):
    """Resolve one region per mouse on copied selections, never in source files."""
    regions = {}
    explicit_none = set()
    for index, row in enumerate(rows):
        if not (row.get("include_lfp") or row.get("include_movement")):
            continue
        raw_region = str(row.get("lfp_region") or "").strip()
        if raw_region and is_explicit_none_value(raw_region):
            row["lfp_region"] = ""
            explicit_none.add(index)
            continue
        region = raw_region.upper()
        region = "RSC" if region == "RSP" else region
        row["lfp_region"] = region
        regions.setdefault(row["mouse_id"], set()).update([region] if region else [])
    for mouse, values in regions.items():
        if len(values) > 1:
            raise ValueError(f"Conflicting LFP regions for mouse {mouse}: {', '.join(sorted(values))}. "
                             "Select recordings with one region or correct their source metadata.")
    for index, row in enumerate(rows):
        if index in explicit_none:
            row.update(trial_fields(row))
            continue
        values = regions.get(row["mouse_id"], set())
        if not row.get("lfp_region") and len(values) == 1:
            row["lfp_region"] = next(iter(values))
        row.update(trial_fields(row))
    return rows

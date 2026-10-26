"""Derived region membership and group-only mouse/cell exclusions."""
from dataclasses import dataclass


def cell_identity(row):
    return tuple(str(row.get(key, "")) for key in ("mouse_id", "recording_date", "raw_cell_id"))


@dataclass(frozen=True)
class GroupExclusions:
    excluded_mouse_ids: tuple = ()
    excluded_cells: tuple = ()

    def __post_init__(self):
        mice = tuple(sorted({str(mouse) for mouse in self.excluded_mouse_ids}))
        cells = tuple(sorted({tuple(str(value) for value in cell) for cell in self.excluded_cells}))
        if any(len(cell) != 3 for cell in cells):
            raise ValueError("Excluded cells require mouse ID, recording date and raw cell ID")
        object.__setattr__(self, "excluded_mouse_ids", mice)
        object.__setattr__(self, "excluded_cells", cells)

    @classmethod
    def from_value(cls, value=None):
        return value if isinstance(value, cls) else cls(**(value or {}))

    def reason(self, row, signal):
        if str(row["mouse_id"]) in self.excluded_mouse_ids:
            return "Mouse excluded from groups"
        if signal in {"vm", "ramp"} and cell_identity(row) in self.excluded_cells:
            return "Cell excluded from whole-cell groups"
        return ""

    def includes(self, row, signal):
        return not self.reason(row, signal)


def group_regions(row, signal):
    """Keep the recorded region and add DS membership for whole-cell striatum."""
    region = row["vm_region" if signal == "ramp" else signal + "_region"]
    return (region, "DS") if signal in {"vm", "ramp"} and region.strip().upper() in {"DMS", "DLS"} else (region,)


def matches_group(row, group):
    signal = group["signal"]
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

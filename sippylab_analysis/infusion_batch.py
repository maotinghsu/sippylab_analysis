"""Small, testable input and queue helpers for the multi-cell infusion GUI.

No Qt, tracking, source writes or positional pairing live here. Raw acquisition
IDs are retained, including when a different cell is rejected by the reviewer.
"""
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
import re

import pandas as pd

from .infusion_intrinsic import recording_ids, source_identity


def group_recording_paths(paths, expected_mouse=None):
    """Validate the whole selection before returning numerically ordered cells.

    Duplicate IDs (even from another directory) and overlapping sweep ranges
    are errors. Do not silently double-count data or pick one file arbitrarily.
    """
    entries, seen = [], set()
    for value in paths:
        path = Path(value).resolve()
        mouse, cell, name = recording_ids(path)
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", name.rsplit("_", 1)[-1])
        if path.suffix.lower() != ".h5" or not match:
            raise ValueError(f"Expected MouseID_CellID_FirstSweep[-LastSweep].h5: {path.name}")
        if not path.is_file():
            raise ValueError(f"Recording does not exist: {path}")
        first, last = int(match[1]), int(match[2] or match[1])
        if first > last:
            raise ValueError(f"Reversed sweep range: {path.name}")
        if name.casefold() in seen:
            raise ValueError(f"Duplicate recording: {name}. Select each acquisition once.")
        seen.add(name.casefold())
        entries.append((mouse, cell, first, last, str(path)))
    mice = {entry[0] for entry in entries}
    if len(mice) > 1 or (expected_mouse and mice and mice != {expected_mouse}):
        raise ValueError(f"One mouse per pipeline. Selected {', '.join(sorted(mice))}; expected {expected_mouse or 'one mouse'}.")
    groups, previous = {}, {}
    for mouse, cell, first, last, path in sorted(entries, key=lambda e: (int(e[1]), e[2], e[3])):
        if int(cell) in previous and previous[int(cell)][0] != cell:
            raise ValueError(f"Ambiguous raw cell IDs {cell} and {previous[int(cell)][0]}; do not mix zero-padded IDs")
        if cell in groups and first <= previous[int(cell)][1]:
            raise ValueError(f"Overlapping sweep ranges for raw cell {cell}: {Path(path).name}")
        groups.setdefault(cell, []).append(path)
        previous[int(cell)] = (cell, last)
    return groups


SHEET_FIELDS = {
    "Mouse Name": "mouse_id", "Date": "recording_date", "DOB": "date_of_birth",
    "DOE": "date_of_experiment", "Strain": "strain", "Genotype": "genotype",
    "Sex": "sex", "Group": "group", "Brain Region": "whole_cell_region_default",
    "Brain Region_Vm": "whole_cell_region_vm",
    "Brain Region_LFP": "lfp_region_default",
    "Brain Region_FP": "fp_region_default",
    "Treatment": "sheet_treatment", "Dose(mg/kg)": "sheet_dose_mg_kg",
    "Administration": "administration",
}


def sheet_value(value):
    """Convert missing Excel cells to empty text, dates to portable ISO strings."""
    if pd.isna(value):
        return ""
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()
    return value.item() if hasattr(value, "item") else value


def read_recording_sheet(path):
    """Read only the Information worksheet; return rows for explicit selection.

    Treatment/dose names are deliberately prefixed with 'sheet_': they are
    provenance, NOT session treatment assignments. Pairing owns those values.
    """
    before = source_identity(path)
    frame = pd.read_excel(path, sheet_name="Information")
    # Lab sheets use both 'Dose(mg/kg)' and 'Dose (mg/kg)'. Ignore whitespace
    # and case, but retain units/punctuation so a different unit is not relabeled.
    normalize = lambda label: re.sub(r"\s+", "", str(label)).casefold()
    columns = {}
    for label, target in SHEET_FIELDS.items():
        matches = [column for column in frame.columns if normalize(column) == normalize(label)]
        if len(matches) > 1:
            raise ValueError(f"Information worksheet has ambiguous columns for {label}")
        if matches:
            columns[target] = matches[0]
    if "mouse_id" not in columns:
        raise ValueError("Information worksheet needs a 'Mouse Name' column")
    rows = []
    for index, row in frame.iterrows():
        if not str(sheet_value(row[columns["mouse_id"]])).strip():
            continue
        values = {target: sheet_value(row[source]) for target, source in columns.items()}
        if "whole_cell_region_vm" in values:
            vm_val = str(values.pop("whole_cell_region_vm") or "").strip()
            if vm_val or not str(values.get("whole_cell_region_default") or "").strip():
                values["whole_cell_region_default"] = vm_val
        rows.append(dict(values=values, provenance=dict(source=before, worksheet="Information",
                                                        excel_row=int(index) + 2, source_columns=columns)))
    if not rows:
        raise ValueError("Information worksheet has no populated mouse rows")
    if before != source_identity(path):
        raise ValueError("Recording sheet changed while reading; select it again")
    return rows


@dataclass
class StageQueue:
    """In-memory review queue. Pause/failed never means accepted or rejected.

    Continue skips failed items so a bad cell need not block other cells. Retry
    explicitly selects one failed item. The GUI validates the prerequisites
    before advancing stages; this class owns only each item's review state.
    """
    stage: str = ""
    items: list = field(default_factory=list)
    states: dict = field(default_factory=dict)
    current: object = None
    running: bool = False

    def configure(self, stage, items):
        if self.running:
            raise ValueError("Stop the active queue before changing stages")
        self.stage, self.items = stage, list(items)
        self.states = {item: "pending" for item in self.items}
        self.current = None

    def next(self, retry=False):
        if self.running:
            return None
        eligible = {"failed"} if retry else {"pending", "paused"}
        key = next((item for item in self.items if self.states[item] in eligible), None)
        self.current, self.running = key, key is not None
        if key is not None:
            self.states[key] = "running"
        return key

    def finish(self, status):
        if status not in {"accepted", "rejected", "skipped", "paused", "failed"}:
            raise ValueError(f"Invalid queue result: {status}")
        if self.current is not None:
            self.states[self.current] = status
        self.running = False

    @property
    def complete(self):
        return bool(self.items) and all(value in {"accepted", "rejected", "skipped"}
                                        for value in self.states.values())

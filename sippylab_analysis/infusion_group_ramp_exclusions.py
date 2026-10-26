"""Recording-period exclusions used only by ramp group analysis."""
from dataclasses import dataclass

from .infusion_group_membership import GroupExclusions


def ramp_period_identity(row, period):
    return tuple(str(row[key]) for key in ("path", "raw_cell_id", "session_id")) + (period,)


def is_following_ramp(row):
    return bool(row.get("ramp_reference") or row.get("baseline_reference", {}).get("role") == "followup")


@dataclass(frozen=True)
class RampGroupExclusions:
    excluded_periods: tuple = ()

    def __post_init__(self):
        periods = tuple(sorted({tuple(str(value) for value in entry) for entry in self.excluded_periods}))
        if any(len(entry) != 4 or entry[-1] not in {"pre", "post"} for entry in periods):
            raise ValueError("Ramp exclusions require source path, raw cell ID, session ID and pre/post period")
        object.__setattr__(self, "excluded_periods", periods)

    @classmethod
    def from_value(cls, value=None):
        return value if isinstance(value, cls) else cls(**(value or {}))

    def reason(self, row, period):
        if ramp_period_identity(row, period) in self.excluded_periods:
            label = "Following" if period == "post" and is_following_ramp(row) else period.upper()
            return label + " excluded from ramp groups"
        return ""


def annotate_ramp_group(record, source, group_exclusions=None, ramp_exclusions=None):
    """Keep saved measurements intact and describe effective recording-level pairs."""
    import numpy as np

    broad = GroupExclusions.from_value(group_exclusions)
    periods = RampGroupExclusions.from_value(ramp_exclusions)
    meta, ramp = record["metadata"], record["ramp"]
    following = is_following_ramp(meta)
    statuses = {}
    for period in ("pre", "post"):
        owner = source if following and period == "pre" else record
        following_label = f"Following {ramp['following_index']}" if ramp.get("following_index") else "Following"
        label = "Original PRE" if following and period == "pre" else following_label if following else period.upper()
        if owner is None:
            statuses[period] = dict(mean_pA=np.nan, included_accepted_count=0, excluded=False,
                eligible=False, reason="Select the original ramp reference for Following", label=label)
            continue
        row, info = owner["metadata"], owner["ramp"]["periods"][period]
        # A broad exclusion on the later recording also prevents its comparison.
        exclusion = broad.reason(meta, "ramp") or broad.reason(row, "ramp") or periods.reason(row, period)
        reason = exclusion or info["reason"]
        statuses[period] = dict(mean_pA=info["mean_pA"],
            included_accepted_count=0 if exclusion else info["valid_count"], excluded=bool(exclusion),
            eligible=not reason, reason=reason, label=label,
            source_identity=list(ramp_period_identity(row, period)))
    pair = np.array([statuses[p]["mean_pA"] if statuses[p]["eligible"] else np.nan for p in ("pre", "post")])
    ramp.update(group_periods=statuses, group_pair=pair, group_paired_eligible=bool(np.isfinite(pair).all()),
        group_reason="; ".join(info["label"] + ": " + info["reason"] for info in statuses.values() if info["reason"]))


def ramp_exclusion_audit(records, group_exclusions=None, ramp_exclusions=None):
    """Include directly excluded measurements and dependent Following baselines."""
    lookup = {tuple(str(r["metadata"][key]) for key in ("path", "raw_cell_id", "session_id")): r
              for r in records if "ramp" in r}
    audit = []
    for record in records:
        if "ramp" not in record:
            continue
        meta = record["metadata"]
        reference = meta.get("ramp_reference") or (
            (meta["path"], meta["raw_cell_id"], meta.get("baseline_reference", {}).get("session_id"))
            if is_following_ramp(meta) else None)
        source = lookup.get(tuple(str(v) for v in reference)) if reference else record
        # Also support older caller-created results without group annotations.
        view = dict(record, ramp=dict(record["ramp"]))
        annotate_ramp_group(view, source, group_exclusions, ramp_exclusions)
        for period, status in view["ramp"]["group_periods"].items():
            if not status["excluded"]:
                continue
            owner = status["source_identity"]
            audit.append(dict({key: meta.get(key) for key in
                ("path", "mouse_id", "recording_date", "raw_cell_id", "session_id", "treatment", "dose_mg_kg")},
                saved_period=period, display_period=status["label"],
                following_index=record["ramp"].get("following_index", 0),
                source_path=owner[0], source_raw_cell_id=owner[1], source_session_id=owner[2],
                original_source_path=str(reference[0]) if reference else str(meta["path"]),
                original_source_raw_cell_id=str(reference[1]) if reference else str(meta["raw_cell_id"]),
                original_source_session_id=str(reference[2]) if reference else str(meta["session_id"]),
                reason=status["reason"]))
    return audit

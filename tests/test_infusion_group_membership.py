"""DS pooling and group-only exclusions across calculations, previews and saves."""
from copy import deepcopy
from dataclasses import asdict
import json

import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import Qt

from sippylab_analysis import infusion_group as analysis
from sippylab_analysis.infusion_dataset import _read_node
from sippylab_analysis.infusion_group import (
    GroupParameters, analyze_recording, build_groups, attach_followup_groups)
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_membership import GroupExclusions, cell_identity, lfp_identity
from sippylab_analysis.infusion_group_movement import (
    MovementGroupParameters, build_movement_groups, build_movement_bin_groups,
    attach_followup_movement_groups)
from sippylab_analysis.infusion_group_plots import (
    HeatmapDisplay, group_heatmap, figure_choices, make_figure, save_group_results)
from sippylab_analysis.infusion_group_ramps import build_ramp_groups
from test_infusion_batch import app
from test_infusion_categories import movement, ramp_record, dispose
from test_infusion_group import metadata, numerical_session


@pytest.fixture
def template():
    return analyze_recording(numerical_session(500), metadata(), GroupParameters(lfp_filter_enabled=False))


def recording(template, mouse="M1", cell="1", region="DLS", value=1., ordinal=1):
    record = deepcopy(template)
    meta = record["metadata"]
    source = f"{mouse}_{cell}_{ordinal:04d}"
    meta.update(mouse_id=mouse, raw_cell_id=cell, vm_region=region,
                source_recording_id=source, session_id=source,
                acquisition_start=f"2026-09-14T10:00:{ordinal:02d}")
    if record.get("signals"):
        data = record["signals"]["vm"]
        for period, offset in (("pre", 0), ("post", 2)):
            data["windows"][period]["mean"] = value + offset
            data["sd_windows"][period]["sd"] = value + offset
            data["spectrum"][period + "_psd"] *= value
        data["spectrum"]["psd"] *= value
    return record


def find_group(groups, signal="vm", region="DS", **fields):
    return next(g for g in groups if g.get("signal") == signal and g.get("region") == region
                and all(g[k] == v for k, v in fields.items()))


def test_ds_weights_cells_equally_and_keeps_original_groups(template):
    records = [recording(template, value=1), recording(template, value=3, ordinal=2),
               recording(template, cell="2", value=4, ordinal=3),
               recording(template, mouse="M2", region="DMS", value=10)]
    before = deepcopy(records)
    groups = build_groups(records)
    ds = find_group(groups)
    np.testing.assert_allclose(ds["mean_statistics"]["mean"], [16/3, 22/3])
    np.testing.assert_allclose(ds["mean_statistics"]["sem"], [np.std([2, 4, 10], ddof=1)/np.sqrt(3)]*2)
    assert ds["mean_statistics"]["n"] == 3 and ds["mouse_count"] == 2
    assert len(ds["moving"]["units"]) == len(ds["bins"]["units"]) == len(ds["power_series"]["units"]) == 3
    regional = find_group(groups, region="DLS")
    np.testing.assert_allclose(regional["mean_statistics"]["mean"], [3, 5])
    np.testing.assert_allclose(find_group(groups, region="DMS")["mean_statistics"]["mean"], [10, 12])
    assert {g["region"] for g in groups if g["signal"] == "lfp"} == {"RSC"}
    np.testing.assert_allclose(ds["pre_psd"], template["signals"]["vm"]["spectrum"]["pre_psd"]*16/3)
    assert np.all(ds["pre_psd_n"] == 3)
    for actual, original in zip(records, before):
        assert actual["metadata"] == original["metadata"]
        np.testing.assert_equal(actual["signals"]["vm"]["spectrum"]["psd"], original["signals"]["vm"]["spectrum"]["psd"])


@pytest.mark.parametrize("field,value", [("cell_type", "D2"), ("treatment", "Saline"), ("dose_mg_kg", "15")])
def test_ds_separates_conditions_and_cell_types(template, field, value):
    first, second = recording(template), recording(template, mouse="M2", region="DMS")
    second["metadata"][field] = value
    groups = [g for g in build_groups([first, second]) if g["signal"] == "vm" and g["region"] == "DS"]
    assert len(groups) == 2 and all(len(g["units"]) == 1 for g in groups)


def test_ds_uses_metric_specific_eligibility_and_single_available_region(template):
    first, second = recording(template, value=4), recording(template, mouse="M2", region="DMS", value=10)
    second["signals"]["vm"]["windows"]["post"]["mean"] = np.nan
    ds = find_group(build_groups([first, second]))
    assert ds["mean_statistics"]["n"] == 1 and ds["sd_statistics"]["n"] == 2
    np.testing.assert_allclose(ds["mean_statistics"]["mean"], [4, 6])
    np.testing.assert_allclose(find_group(build_groups([first]))["mean_statistics"]["mean"], [4, 6])
    other = recording(template, region="RSC")
    assert all(g["region"] != "DS" for g in build_groups([other]))


def test_cell_exclusions_match_full_identity_and_preserve_lfp(template):
    records = [recording(template), recording(template, mouse="M2"),
               recording(template, ordinal=2), recording(template, ordinal=3)]
    records[-1]["metadata"]["recording_date"] = "2026-09-15"
    exclusions = GroupExclusions(excluded_cells=[cell_identity(records[0]["metadata"])])
    ds = find_group(build_groups(records, exclusions))
    assert {tuple(u["unit"]) for u in ds["units"]} == {
        ("M2", "2026-09-14", "1"), ("M1", "2026-09-15", "1")}
    lfp = find_group(build_groups(records, exclusions), signal="lfp", region="RSC")
    assert len(lfp["units"]) == 2
    assert records[0]["metadata"]["source_recording_id"] in {u["unit"][2] for u in lfp["units"]}
    assert GroupExclusions.from_value(json.loads(json.dumps(asdict(exclusions)))) == exclusions


def test_mouse_exclusions_affect_all_groups_and_allow_empty_results(template):
    records = [recording(template), recording(template, mouse="M2", region="DMS")]
    groups = build_groups(records, GroupExclusions(excluded_mouse_ids=["M1"]))
    assert all({u["mouse_id"] for u in g["units"]} == {"M2"} for g in groups)
    assert build_groups(records, GroupExclusions(excluded_mouse_ids=["M1", "M2"])) == []
    assert len(records) == 2 and "vm" in records[0]["signals"]


def test_ds_heatmap_and_figures_select_pooled_eligible_records(template):
    records = [recording(template, value=2), recording(template, mouse="M2", region="DMS", value=8)]
    combined = dict(records=records, groups=build_groups(records))
    pooled = group_heatmap(combined, find_group(combined["groups"]), HeatmapDisplay())
    single = group_heatmap(dict(records=[template]), find_group(build_groups([template]), region="DLS"), HeatmapDisplay())
    np.testing.assert_allclose(pooled["psd"], single["psd"]*5)
    assert np.nanmax(pooled["contributing_units"]) == 2
    exclusions = GroupExclusions(excluded_mouse_ids=["M1"])
    result = dict(records=records, parameters=asdict(GroupParameters()), groups=build_groups(records, exclusions),
                  group_exclusions=asdict(exclusions))
    ds = find_group(result["groups"])
    heatmap = group_heatmap(result, ds, HeatmapDisplay())
    expected = group_heatmap(dict(result, groups=build_groups(records)),
                             find_group(build_groups([records[1]]), region="DMS"), HeatmapDisplay())
    np.testing.assert_allclose(heatmap["psd"], expected["psd"])
    assert np.nanmax(heatmap["contributing_units"]) == 1
    for choice in figure_choices(result):
        if choice.get("index") == result["groups"].index(ds) and choice["kind"] == "heatmap":
            fig = make_figure(result, choice)
            assert fig.axes
            fig.clear()


def test_lfp_striatal_regions_are_kept_separate(template):
    first, second = recording(template), recording(template, mouse="M2", region="DMS")
    first["metadata"]["lfp_region"] = "DLS"
    second["metadata"]["lfp_region"] = "DMS"
    groups = build_groups([first, second])
    assert {g["region"] for g in groups if g["signal"] == "lfp"} == {"DLS", "DMS"}
    assert len(find_group(groups)["units"]) == 2


def test_linked_ds_followups_cannot_reintroduce_excluded_cells(template):
    first, excluded = recording(template), recording(template, mouse="M2", region="DMS")
    records = [first, excluded]
    for source in (first, excluded):
        later = deepcopy(source)
        later["linked_followup"] = True
        later["metadata"]["baseline_reference"] = dict(role="followup", session_id=source["metadata"]["session_id"],
                                                       elapsed_from_infusion_s=300.)
        later["metadata"]["session_id"] += "_later"
        for item in later["signals"].values():
            item["followup"] = dict(mean=20., sd=3.)
            item["spectrum"]["followup_comparison_power"] = 5.
        records.append(later)
    exclusions = GroupExclusions(excluded_cells=[cell_identity(excluded["metadata"])])
    groups = build_groups(records, exclusions)
    # Unit membership must also protect a caller that omits exclusions at attachment.
    attach_followup_groups(groups, records)
    ds = find_group(groups)
    assert ds["linked_timepoints"]["mean"]["units"] == [list(cell_identity(first["metadata"]))]
    assert ds["linked_timepoints"]["mean"]["values"].shape == (1, 3)


def test_ramp_ds_pooling_exclusions_and_following_timepoints():
    first = ramp_record("first", [10]*3, [20]*3)
    second = ramp_record("second", [30]*3, [40]*3)
    second["metadata"].update(mouse_id="M2", vm_region="DMS")
    later = ramp_record("later", [], [50]*3, first)
    records = [first, second, later]
    ds = find_group(build_ramp_groups(records), signal="ramp", comparison="post")
    np.testing.assert_allclose(ds["rheobase_statistics"]["mean"], [20, 30])
    following = find_group(build_ramp_groups(records), signal="ramp", comparison="following")
    np.testing.assert_allclose(following["rheobase_statistics"]["mean"], [10, 50])
    exclusions = GroupExclusions(excluded_cells=[cell_identity(first["metadata"])])
    groups = build_ramp_groups(records, exclusions)
    assert all(g["comparison"] == "post" for g in groups)
    np.testing.assert_allclose(find_group(groups, signal="ramp")["rheobase_statistics"]["mean"], [30, 40])
    assert later["ramp"]["ignored_pre"] and later["ramp"]["pair"].tolist() == [10, 50]


@pytest.fixture
def movement_template():
    record = movement()
    for info in record["movement"]["types"].values():
        for period in info["periods"].values():
            for signal in ("vm", "lfp"):
                period["traces"][signal] = dict(events=np.ones((2, len(record["movement"]["trace_time_s"]))))
    return record


def test_movement_exclusions_preserve_lfp_behavior_and_rebuild_ds(movement_template):
    records = [recording(movement_template), recording(movement_template, mouse="M2", region="DMS")]
    ex = GroupExclusions(excluded_cells=[cell_identity(records[0]["metadata"])])
    groups = build_movement_groups(records, MovementGroupParameters(1), ex)
    assert len(find_group(groups, movement_type="whisker")["units"]) == 1
    assert len(find_group(groups, signal="lfp", region="RSC", movement_type="whisker")["units"]) == 2
    rate = find_group(groups, signal="rate", region="", movement_type="whisker")
    assert len(rate["units"]) == 2
    assert len(build_movement_bin_groups(records, ex)[0]["units"]) == 2
    all_ex = GroupExclusions(excluded_mouse_ids=["M1", "M2"])
    assert build_movement_groups(records, group_exclusions=all_ex) == []
    assert build_movement_bin_groups(records, all_ex) == []


def test_movement_ds_followups_respect_excluded_units(movement_template):
    first, excluded = recording(movement_template), recording(movement_template, mouse="M2", region="DMS")
    records = [first, excluded]
    for source in (first, excluded):
        later = deepcopy(source)
        later["linked_followup"] = True
        later["metadata"]["baseline_reference"] = dict(role="followup", session_id=source["metadata"]["session_id"])
        for info in later["movement"]["types"].values():
            info["periods"]["followup"] = info["periods"]["early"]
        records.append(later)
    ex = GroupExclusions(excluded_cells=[cell_identity(excluded["metadata"])])
    groups = build_movement_groups(records[:2], MovementGroupParameters(1), ex)
    attach_followup_movement_groups(groups, records, 1)
    ds = find_group(groups, movement_type="whisker")
    assert ds["followup"]["included_events"] == 2
    assert np.all(ds["followup"]["n"] == 1)


@pytest.mark.parametrize("category", ["infusion", "intrinsic", "movement"])
def test_analysis_keeps_excluded_individuals_and_saves_audit(monkeypatch, tmp_path, category):
    from test_infusion_group_movement import synthetic_session, source_row
    from sippylab_analysis.infusion_group_movement import MOVEMENT_TYPES, MovementParameters, review_signature
    session, row = synthetic_session(), source_row()
    session["metadata"] = {}
    session["ramps"] = dict(pre=dict(status="recorded", mean_pA=10, valid_count=3, expected_count=3),
                            post=dict(status="recorded", mean_pA=20, valid_count=3, expected_count=3))
    row.update(source_recording_id=row["session_id"], include_vm=True, include_lfp=True,
               include_ramp=True, include_movement=True)
    row["movement_reviews"] = {name: dict(status="approved", signature=review_signature(row, MovementParameters()))
                               for name in MOVEMENT_TYPES}
    monkeypatch.setattr(analysis, "check_source", lambda row: None)
    monkeypatch.setattr(analysis, "load_dataset", lambda path: session)
    monkeypatch.setattr(analysis, "get_session", lambda dataset, cell, name: dataset)
    ex = GroupExclusions(excluded_mouse_ids=[row["mouse_id"]])
    result = analysis.analyze_datasets([row], GroupParameters(lfp_filter_enabled=False),
                                      analysis_category=category, group_exclusions=ex)
    assert len(result["records"]) == 1
    assert result["groups"] == result["movement_groups"] == result["movement_bin_groups"] == []
    assert result["group_exclusion_audit"] and result["lfp_trial_selection"] == []
    folder = save_group_results(result, tmp_path, save_figures=False)
    assert json.loads((folder / "group_exclusions.json").read_text())["excluded_mouse_ids"] == [row["mouse_id"]]
    assert set(pd.read_csv(folder / "group_exclusions.csv")["reason"]) == {"Mouse excluded from groups"}
    with h5py.File(folder / "group_results.h5") as handle:
        assert len(_read_node(handle["records"])) == 1
        assert _read_node(handle["group_exclusion_audit"])


def test_ds_exports_keep_regions_and_exclusion_identity(template, tmp_path):
    records = [recording(template), recording(template, mouse="M2", region="DMS")]
    rows = [r["metadata"] for r in records]
    ex = GroupExclusions(excluded_cells=[cell_identity(rows[0])])
    result = dict(records=records, selection=rows, parameters=asdict(GroupParameters()), skipped=[],
                  groups=build_groups(records, ex), group_exclusions=asdict(ex))
    folder = save_group_results(result, tmp_path, save_figures=False)
    assert "DS" in set(pd.read_csv(folder / "psd_groups.csv")["region"])
    assert len(pd.read_csv(folder / "recordings.csv")) == 4
    audit = pd.read_csv(folder / "group_exclusions.csv")
    assert set(audit["signal"]) == {"vm"}
    assert json.loads((folder / "group_exclusions.json").read_text())["excluded_cells"] == [list(cell_identity(rows[0]))]
    with h5py.File(folder / "group_results.h5") as handle:
        groups = _read_node(handle["groups"])
        assert len(find_group(groups)["units"]) == 1
        assert _read_node(handle["records"])[0]["metadata"]["vm_region"] == "DLS"


def test_gui_exclusions_preserve_selection_reset_and_worker_configuration(app, template, monkeypatch):
    window = InfusionGroupWindow()
    first, second = recording(template), recording(template, mouse="M2", region="DMS")
    for record in (first, second):
        record["metadata"].update(include_ramp=False, include_movement=False, version_conflict=False,
                                  ramp_pre="not_recorded", ramp_post="not_recorded")
    rows = [r["metadata"] for r in (first, second)]
    try:
        window.catalog_ready(deepcopy(rows))
        window.exclusions_box.setChecked(True)
        window.results.update(infusion={}, intrinsic={}, movement={})
        window.excluded_cells.item(0).setCheckState(Qt.Checked)
        assert window._group_exclusions.excluded_cells == (cell_identity(rows[0]),)
        assert not window.results and not window.save_button.isEnabled()
        assert window.table.item(0, 0).checkState() == Qt.Checked
        assert "cell" in window.table.item(0, 15).text()
        window.excluded_mice.item(1).setCheckState(Qt.Checked)
        window.catalog_ready(deepcopy(rows))
        assert window._group_exclusions.excluded_mouse_ids == ("M2",)
        assert window._group_exclusions.excluded_cells == (cell_identity(rows[0]),)
        captured = []
        monkeypatch.setattr(analysis, "analyze_datasets", lambda *args, **kwargs: captured.append(kwargs))
        monkeypatch.setattr("sippylab_analysis.infusion_group_gui.analyze_datasets", analysis.analyze_datasets)
        monkeypatch.setattr(window, "task", lambda fn, ready: fn(lambda message: None, lambda: False))
        window.analyze(category="infusion")
        assert captured[0]["group_exclusions"] == window._group_exclusions
        window.clear_group_exclusions()
        assert window._group_exclusions == GroupExclusions()
        window.excluded_mice.item(0).setCheckState(Qt.Checked)
        window.clear()
        assert window._group_exclusions == GroupExclusions() and window.excluded_mice.count() == 0
    finally:
        dispose(window)


def test_gui_movement_threshold_rebuild_uses_exclusions(app, movement_template, monkeypatch):
    window = InfusionGroupWindow()
    records = [recording(movement_template), recording(movement_template, mouse="M2", region="DMS")]
    ex = GroupExclusions(excluded_cells=[cell_identity(records[0]["metadata"])])
    result = dict(records=records, group_exclusions=asdict(ex), movement_group_parameters={}, movement_groups=[])
    try:
        window.results["movement"] = result
        monkeypatch.setattr(window, "populate_movement_results", lambda: None)
        window.movement_min_events.setValue(1)
        window.apply_movement_group_minimum()
        ds = find_group(result["movement_groups"], movement_type="whisker")
        assert {u["mouse_id"] for u in ds["units"]} == {"M2"}
    finally:
        dispose(window)


def test_lfp_exclusions_separate_by_mouse_and_treatment_preserve_vm_and_other_treatments(
        app, template, movement_template, tmp_path):
    m1_sal = recording(template, mouse="M1", cell="1", region="DLS", ordinal=1)
    m1_sal["metadata"].update(treatment="Saline", dose_mg_kg="0", lfp_region="RSC")
    m1_coc = recording(template, mouse="M1", cell="2", region="DLS", ordinal=2)
    m1_coc["metadata"].update(treatment="Cocaine", dose_mg_kg="10", lfp_region="RSC")
    m2_sal = recording(template, mouse="M2", cell="3", region="DLS", ordinal=1)
    m2_sal["metadata"].update(treatment="Saline", dose_mg_kg="0", lfp_region="RSC")

    records = [m1_sal, m1_coc, m2_sal]
    exclusions = GroupExclusions(excluded_lfp=[lfp_identity(m1_sal["metadata"])])
    assert exclusions.excluded_lfp == (("M1", "Saline"),)
    assert exclusions.reason(m1_sal["metadata"], "lfp") == "LFP excluded from LFP groups"
    assert exclusions.reason(m1_sal["metadata"], "vm") == ""
    assert exclusions.reason(m1_coc["metadata"], "lfp") == ""

    groups = build_groups(records, exclusions)
    sal_lfp = find_group(groups, signal="lfp", region="RSC", treatment="Saline")
    coc_lfp = find_group(groups, signal="lfp", region="RSC", treatment="Cocaine")
    sal_vm = find_group(groups, signal="vm", region="DLS", treatment="Saline")
    assert [u["mouse_id"] for u in sal_lfp["units"]] == ["M2"]
    assert [u["mouse_id"] for u in coc_lfp["units"]] == ["M1"]
    assert sorted(u["mouse_id"] for u in sal_vm["units"]) == ["M1", "M2"]

    # Movement groups also exclude M1 Saline LFP while keeping M1 Cocaine LFP and M1 Saline Vm/rate
    mv_sal = recording(movement_template, mouse="M1", cell="1", region="DLS", ordinal=1)
    mv_sal["metadata"].update(treatment="Saline", dose_mg_kg="0", lfp_region="RSC")
    mv_coc = recording(movement_template, mouse="M1", cell="2", region="DLS", ordinal=2)
    mv_coc["metadata"].update(treatment="Cocaine", dose_mg_kg="10", lfp_region="RSC")
    mv_groups = build_movement_groups([mv_sal, mv_coc], MovementGroupParameters(1), exclusions)
    assert not any(g["signal"] == "lfp" and g["treatment"] == "Saline" for g in mv_groups)
    assert any(g["signal"] == "lfp" and g["treatment"] == "Cocaine" for g in mv_groups)
    assert any(g["signal"] == "vm" and g["treatment"] == "Saline" for g in mv_groups)
    assert any(g["signal"] == "rate" and g["treatment"] == "Saline" for g in mv_groups)

    # Exports & JSON/HDF5 round-trip
    result = dict(
        records=records,
        selection=[r["metadata"] for r in records],
        parameters=asdict(GroupParameters()),
        skipped=[],
        groups=groups,
        group_exclusions=asdict(exclusions),
    )
    folder = save_group_results(result, tmp_path, save_figures=False)
    loaded_json = json.loads((folder / "group_exclusions.json").read_text())
    assert loaded_json["excluded_lfp"] == [["M1", "Saline"]]
    assert GroupExclusions.from_value(loaded_json) == exclusions
    audit = pd.read_csv(folder / "group_exclusions.csv")
    assert list(audit["signal"]) == ["lfp"] and list(audit["treatment"]) == ["Saline"]

    # GUI checklist separated by mouse / treatment, persists across reload, updates table & clears
    window = InfusionGroupWindow()
    try:
        rows = [dict(r["metadata"], include_ramp=False, include_movement=False, version_conflict=False,
                     ramp_pre="not_recorded", ramp_post="not_recorded") for r in records]
        window.catalog_ready(deepcopy(rows))
        items = [window.excluded_lfp.item(i).data(Qt.UserRole) for i in range(window.excluded_lfp.count())]
        assert items == [("M1", "Cocaine"), ("M1", "Saline"), ("M2", "Saline")]
        sal_idx = items.index(("M1", "Saline"))
        window.excluded_lfp.item(sal_idx).setCheckState(Qt.Checked)
        assert window._group_exclusions.excluded_lfp == (("M1", "Saline"),)
        assert window.table.item(0, 15).text() == "LFP groups: mouse / treatment"
        assert window.table.item(1, 15).text() == "Included"
        assert "1 LFP" in window.exclusion_summary.text()

        # Reloading retains checked LFP exclusion
        window.catalog_ready(deepcopy(rows))
        assert window._group_exclusions.excluded_lfp == (("M1", "Saline"),)
        window.clear_group_exclusions()
        assert window._group_exclusions.excluded_lfp == ()
        assert window.table.item(0, 15).text() == "Included"
    finally:
        dispose(window)

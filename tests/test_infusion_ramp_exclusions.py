"""Period-specific ramp exclusions, baseline dependencies and GUI/export isolation."""
from copy import deepcopy
from dataclasses import asdict
import itertools
import json

import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import Qt

from sippylab_analysis import infusion_group as analysis
from sippylab_analysis.infusion_dataset import _read_node
from sippylab_analysis.infusion_group import GroupParameters, build_groups
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_membership import GroupExclusions, cell_identity
from sippylab_analysis.infusion_group_plots import export_tables, save_group_results, figure_choices, make_figure
from sippylab_analysis.infusion_group_ramp_exclusions import RampGroupExclusions, ramp_period_identity, ramp_exclusion_audit
from sippylab_analysis.infusion_group_ramps import build_ramp_groups
from test_infusion_batch import app
from test_infusion_categories import ramp_record, dispose
from test_infusion_group import metadata, numerical_session


def exclusions(*entries):
    return RampGroupExclusions(tuple(ramp_period_identity(record["metadata"], period) for record, period in entries))


def group(groups, label="POST", region="DS"):
    return next(g for g in groups if g["region"] == region and g["period_labels"][1] == label)


@pytest.mark.parametrize("excluded", list(itertools.product([False, True], repeat=3)))
def test_independent_periods_preserve_saved_values_and_following_numbers(excluded):
    original = ramp_record("original", [10]*3, [20]*3)
    later1 = ramp_record("later1", [999]*3, [30]*3, original)
    later2 = ramp_record("later2", [], [40]*3, original)
    records = [original, later1, later2]
    raw = deepcopy([r["ramp"]["periods"] for r in records])
    choices = [(original, "pre"), (original, "post"), (later1, "post")]
    ex = exclusions(*(entry for entry, checked in zip(choices, excluded) if checked))
    groups = build_ramp_groups(records, ramp_exclusions=ex)
    pre, post, following = excluded
    assert group(groups)["rheobase_statistics"]["n"] == int(not pre and not post)
    assert group(groups, "Following 1")["rheobase_statistics"]["n"] == int(not pre and not following)
    assert group(groups, "Following 2")["rheobase_statistics"]["n"] == int(not pre)
    assert later1["ramp"]["following_index"] == 1 and later2["ramp"]["following_index"] == 2
    assert original["ramp"]["pair"].tolist() == [10, 20]
    assert later1["ramp"]["pair"].tolist() == [10, 30]
    for record, before in zip(records, raw):
        assert record["ramp"]["periods"] == before
    expected = [0 if pre else 3, 0 if post else 3]
    assert group(groups)["units"][0]["accepted_counts"] == expected


def test_repeat_pooling_filters_periods_before_counts_and_keeps_equal_cell_weights():
    first = ramp_record("first", [10]*3, [20]*3)
    repeat = ramp_record("repeat", [30]*3, [40]*3)
    second = ramp_record("second", [100]*3, [200]*3)
    second["metadata"].update(mouse_id="M2", vm_region="DMS")
    # A duplicate's provenance must still count once after excluding another recording.
    duplicate = deepcopy(repeat)
    duplicate["metadata"]["session_id"] = "duplicate"
    groups = build_ramp_groups([first, repeat, duplicate, second],
        ramp_exclusions=exclusions((first, "pre"), (repeat, "post"), (duplicate, "post")))
    pooled = group(groups)
    np.testing.assert_equal(pooled["units"][0]["rheobase_pair"], [30, 20])
    assert pooled["units"][0]["accepted_counts"] == [3, 3]
    np.testing.assert_equal(pooled["rheobase_statistics"]["mean"], [65, 110])
    assert pooled["rheobase_statistics"]["n"] == 2
    assert group(groups, region="DMS")["rheobase_statistics"]["n"] == 1


def test_excluding_repeat_can_drop_below_minimum_and_legacy_counts_remain_supported():
    first = ramp_record("first", [10]*2, [20]*2)
    repeat = ramp_record("repeat", [30], [40])
    assert group(build_ramp_groups([first, repeat]))["rheobase_statistics"]["n"] == 1
    excluded = group(build_ramp_groups([first, repeat], ramp_exclusions=exclusions((repeat, "pre"))))
    assert excluded["rheobase_statistics"]["n"] == 0
    assert excluded["units"][0]["accepted_counts"] == [2, 3]
    assert any("requires at least 3" in reason for reason in excluded["units"][0]["eligibility_reasons"])
    legacy = ramp_record("legacy", [50]*4, [60]*4)
    for period in legacy["ramp"]["periods"].values():
        period["sweep_values"] = {}
    result = group(build_ramp_groups([first, legacy], ramp_exclusions=exclusions((legacy, "post"))))
    assert result["units"][0]["accepted_counts"] == [6, 2]
    assert result["rheobase_statistics"]["n"] == 0


@pytest.mark.parametrize("scope", ["cell", "mouse"])
def test_broad_exclusions_still_take_precedence(scope):
    first = ramp_record("first", [10]*3, [20]*3)
    later = ramp_record("later", [], [30]*3, first)
    row = first["metadata"]
    broad = GroupExclusions(excluded_cells=[cell_identity(row)]) if scope == "cell" else GroupExclusions(excluded_mouse_ids=[row["mouse_id"]])
    assert build_ramp_groups([first, later], broad, exclusions((first, "post"))) == []
    assert first["ramp"]["group_paired_eligible"] is False
    assert later["ramp"]["group_paired_eligible"] is False
    assert "excluded" in later["ramp"]["group_reason"]


def test_ramp_only_exclusions_preserve_vm_lfp_and_baseline_is_never_substituted():
    row = metadata(include_ramp=True)
    session = numerical_session(200)
    session["ramps"] = {period: dict(status="recorded", mean_pA=value, valid_count=3, expected_count=3)
                        for period, value in (("pre", 10), ("post", 20))}
    record = analysis.analyze_recording(session, row, GroupParameters(lfp_filter_enabled=False))
    before = build_groups([record])
    build_ramp_groups([record], ramp_exclusions=exclusions((record, "pre")))
    after = build_groups([record])
    for a, b in zip(before, after):
        np.testing.assert_equal(a["mean_statistics"]["mean"], b["mean_statistics"]["mean"])
        np.testing.assert_equal(a["pre_psd"], b["pre_psd"])
    repeat = ramp_record("other baseline", [100]*3, [200]*3)
    later = ramp_record("later", [], [30]*3, record)
    groups = build_ramp_groups([record, repeat, later], ramp_exclusions=exclusions((record, "pre")))
    assert group(groups, "Following 1")["rheobase_statistics"]["n"] == 0


def test_backend_and_exports_keep_saved_pairs_and_audit_baseline_dependencies(monkeypatch, tmp_path):
    rows = [metadata(source=name, include_ramp=True, include_movement=False) for name in ("original", "later")]
    rows[1]["ramp_reference"] = [rows[0][key] for key in ("path", "raw_cell_id", "session_id")]
    sessions = {row["session_id"]: dict(metadata={}, ramps={period: dict(status="recorded", mean_pA=value,
        valid_count=3, expected_count=3) for period, value in (("pre", 10), ("post", 20))}) for row in rows}
    monkeypatch.setattr(analysis, "check_source", lambda row: None)
    monkeypatch.setattr(analysis, "load_dataset", lambda path: sessions)
    monkeypatch.setattr(analysis, "get_session", lambda dataset, cell, name: dataset[name])
    ex = RampGroupExclusions((ramp_period_identity(rows[0], "pre"),))
    result = analysis.analyze_datasets(rows, analysis_category="intrinsic", ramp_exclusions=ex)
    assert len(result["records"]) == 2
    assert all(g["rheobase_statistics"]["n"] == 0 for g in result["groups"])
    assert result["records"][0]["ramp"]["pair"].tolist() == [10, 20]
    audit = result["ramp_exclusion_audit"]
    assert {entry["display_period"] for entry in audit} == {"PRE", "Original PRE"}
    assert all(entry["source_session_id"] == "original" for entry in audit)
    tables = export_tables(result)
    assert tables["ramps"][0]["paired_eligible"] and not tables["ramps"][0]["group_paired_eligible"]
    folder = save_group_results(result, tmp_path, save_figures=False)
    assert json.loads((folder/"ramp_exclusions.json").read_text())["excluded_periods"] == [list(ex.excluded_periods[0])]
    assert set(pd.read_csv(folder/"ramp_exclusions.csv")["display_period"]) == {"PRE", "Original PRE"}
    with h5py.File(folder/"group_results.h5") as handle:
        assert handle.attrs["schema_version"] == "infusion_group_v13"
        assert RampGroupExclusions.from_value(_read_node(handle["ramp_exclusions"])) == ex
        assert len(_read_node(handle["ramp_exclusion_audit"])) == 2
        saved = _read_node(handle["records"])
        assert saved[0]["ramp"]["pair"].tolist() == [10, 20]
    for choice in figure_choices(result):
        if choice["kind"] == "rheobase":
            figure = make_figure(result, choice)
            assert "Paired N=0" in figure._suptitle.get_text()
            figure.clear()


def test_older_callers_default_to_no_exclusions_and_save_empty_audit(tmp_path):
    record = ramp_record("first", [10]*3, [20]*3)
    result = dict(analysis_category="intrinsic", records=[record], groups=build_ramp_groups([record]),
                  parameters=asdict(GroupParameters()), selection=[record["metadata"]], skipped=[])
    assert ramp_exclusion_audit([record]) == []
    folder = save_group_results(result, tmp_path, save_figures=False)
    assert json.loads((folder/"ramp_exclusions.json").read_text()) == {"excluded_periods": []}
    assert pd.read_csv(folder/"ramp_exclusions.csv").empty


def catalog_records():
    first = ramp_record("original", [10]*3, [20]*3)
    later = ramp_record("later", [], [30]*3, first)
    for record in (first, later):
        record["metadata"].update(include_movement=False, ramp_pre="recorded", ramp_post="recorded", version_conflict=False)
    later["metadata"]["ramp_pre"] = "not_recorded"
    return first, later


def test_gui_isolation_clear_selection_retention_worker_and_disabled_periods(app, monkeypatch):
    window = InfusionGroupWindow()
    first, later = catalog_records()
    rows = [r["metadata"] for r in (first, later)]
    try:
        window.catalog_ready(deepcopy(rows))
        table = window.ramp_exclusion_table
        assert table.rowCount() == 2
        assert table.item(0, 4).flags() & Qt.ItemIsUserCheckable
        assert not table.item(0, 6).flags() & Qt.ItemIsEnabled
        assert not table.item(1, 4).flags() & Qt.ItemIsEnabled
        assert table.item(1, 6).flags() & Qt.ItemIsUserCheckable
        window.results.update(infusion={"keep": 1}, movement={"keep": 2}, intrinsic={})
        table.item(0, 5).setCheckState(Qt.Checked)
        assert set(window.results) == {"infusion", "movement"}
        assert window._group_exclusions == GroupExclusions()
        assert window.table.item(0, 2).checkState() == Qt.Checked
        assert window._ramp_exclusions == exclusions((first, "post"))
        added = ramp_record("added", [1]*3, [2]*3)["metadata"]
        added.update(include_movement=False, ramp_pre="not_recorded", ramp_post="recorded", version_conflict=False)
        window.catalog_ready(deepcopy(rows + [added]))
        assert window._ramp_exclusions == exclusions((first, "post"))
        assert not window.ramp_exclusion_table.item(2, 4).flags() & Qt.ItemIsEnabled
        captured = []
        monkeypatch.setattr("sippylab_analysis.infusion_group_gui.analyze_datasets", lambda *args, **kwargs: captured.append(kwargs))
        monkeypatch.setattr(window, "task", lambda fn, ready: fn(lambda message: None, lambda: False))
        window.analyze(category="intrinsic")
        assert captured[0]["ramp_exclusions"] == window._ramp_exclusions
        broad = GroupExclusions(excluded_cells=[cell_identity(rows[0])])
        window._group_exclusions = broad
        window.clear_ramp_exclusions()
        assert window._ramp_exclusions == RampGroupExclusions() and window._group_exclusions == broad
        window.ramp_exclusion_table.item(1, 6).setCheckState(Qt.Checked)
        window.clear()
        assert window._ramp_exclusions == RampGroupExclusions()
        assert window.ramp_exclusion_table.rowCount() == 0
    finally:
        dispose(window)


def test_gui_post_exclusion_follows_saved_measurement_when_role_changes(app):
    window = InfusionGroupWindow()
    first, later = catalog_records()
    rows = [r["metadata"] for r in (first, later)]
    rows[1].pop("ramp_reference")
    try:
        window.catalog_ready(deepcopy(rows))
        window.ramp_exclusion_table.item(1, 5).setCheckState(Qt.Checked)
        window.ramp_link_record.setCurrentIndex(1)
        window.ramp_link_source.setCurrentIndex(1)
        window.apply_ramp_link()
        assert window.ramp_exclusion_table.item(1, 6).checkState() == Qt.Checked
        assert "original" in window.ramp_exclusion_table.item(1, 3).text()
        assert not window.ramp_exclusion_table.item(1, 5).flags() & Qt.ItemIsEnabled
        window.ramp_link_source.setCurrentIndex(0)
        window.apply_ramp_link()
        assert window.ramp_exclusion_table.item(1, 5).checkState() == Qt.Checked
        assert len(window._ramp_exclusions.excluded_periods) == 1
    finally:
        dispose(window)


@pytest.mark.parametrize("entry", [("p", "1", "s", "following"), ("p", "1", "pre")])
def test_invalid_period_identity_is_rejected(entry):
    with pytest.raises(ValueError, match="pre/post"):
        RampGroupExclusions((entry,))

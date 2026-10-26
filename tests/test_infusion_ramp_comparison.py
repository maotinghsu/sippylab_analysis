"""Independent ramp-change comparisons and scrolling dock workspaces."""
from copy import deepcopy
from dataclasses import asdict

import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtCore import QSettings, QPoint
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QGroupBox, QLabel

from sippylab_analysis import infusion_group_plots as plots
from sippylab_analysis.infusion_group import GroupParameters
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_figure_gui import dockify
from sippylab_analysis.infusion_group_ramps import build_ramp_groups
from sippylab_analysis.infusion_group_ramp_comparison import (
    compare_ramp_groups, build_ramp_comparisons, compatible_ramp_groups)
from sippylab_analysis.infusion_dataset import _read_node
from test_infusion_categories import ramp_record, dispose
from test_infusion_ramp_exclusions import exclusions
from test_infusion_batch import app


def records():
    result = []
    for treatment, dose, baseline, changes in (("Saline", "0", 100, [-2, 0, 2]), ("Cocaine", "10", 200, [10, 12, 14])):
        for i, delta in enumerate(changes):
            record = ramp_record(f"{treatment}_{i}", [baseline]*3, [baseline+delta]*3)
            record["metadata"].update(mouse_id=f"{treatment}_{i}", treatment=treatment, dose_mg_kg=dose)
            result.append(record)
    return result


def result_for(records, excluded=None):
    groups = build_ramp_groups(records, ramp_exclusions=excluded)
    return dict(records=records, groups=groups, ramp_comparisons=build_ramp_comparisons(groups),
                analysis_category="intrinsic", parameters=asdict(GroupParameters()), skipped=[],
                selection=[r["metadata"] for r in records])


def by_treatment(groups, treatment, region="DS"):
    return next(group for group in groups if group["treatment"] == treatment and group["region"] == region)


def test_change_comparison_uses_cells_not_absolute_rheobase_and_known_exact_p_value():
    result = result_for(records())
    first = by_treatment(result["groups"], "Saline")
    second = by_treatment(result["groups"], "Cocaine")
    comparison = compare_ramp_groups(first, second)
    assert comparison["first"]["mean_pA"] == 0
    assert comparison["second"]["mean_pA"] == 12
    assert comparison["first"]["sem_pA"] == pytest.approx(2/np.sqrt(3))
    assert comparison["p_value"] == pytest.approx(.1)  # 2 / choose(6, 3), completely separated ranks.
    assert comparison["difference_second_minus_first_pA"] == 12
    assert comparison["first"]["n"] == comparison["second"]["n"] == 3
    assert {c["region"] for c in result["ramp_comparisons"]} == {"DLS", "DS"}
    assert comparison["adjustment"] == "none (unadjusted)"


def test_repeat_pooling_and_exclusions_precede_change_comparison():
    saved = records()
    repeat = deepcopy(saved[0])
    repeat["metadata"]["session_id"] += "_repeat"
    saved.append(repeat)
    result = result_for(saved, exclusions((saved[4], "pre")))
    comparison = next(c for c in result["ramp_comparisons"] if c["region"] == "DS")
    sides = {comparison[side]["treatment"]: comparison[side] for side in ("first", "second")}
    assert sides["Saline"]["n"] == 3  # A repeated recording is not a fourth cell.
    assert sides["Cocaine"]["n"] == 2
    assert sorted(cell["delta_pA"] for cell in sides["Cocaine"]["cells"]) == [10, 14]


@pytest.mark.parametrize("field,value", [("region", "DMS"), ("cell_type", "D2"),
    ("comparison", "following"), ("following_index", 2)])
def test_only_matching_region_type_and_timepoint_can_be_compared(field, value):
    groups = result_for(records())["groups"]
    first, second = by_treatment(groups, "Saline"), deepcopy(by_treatment(groups, "Cocaine"))
    second[field] = value
    assert not compatible_ramp_groups(first, second)
    with pytest.raises(ValueError, match="same region"):
        compare_ramp_groups(first, second)


def test_same_condition_rejected_and_shared_cells_never_get_independent_p_value():
    first = by_treatment(result_for(records())["groups"], "Saline")
    assert not compatible_ramp_groups(first, deepcopy(first))
    second = deepcopy(first)
    second.update(treatment="Cocaine", dose_mg_kg="10")
    comparison = compare_ramp_groups(first, second)
    assert np.isnan(comparison["p_value"])
    assert len(comparison["shared_cells"]) == 3 and "share cells" in comparison["test_status"]


def test_empty_or_single_cell_groups_keep_displayable_values_without_p_value():
    groups = result_for(records())["groups"]
    first, second = by_treatment(groups, "Saline"), deepcopy(by_treatment(groups, "Cocaine"))
    second["units"] = second["units"][:1]
    comparison = compare_ramp_groups(first, second)
    assert comparison["second"]["n"] == 1 and np.isnan(comparison["second"]["sem_pA"])
    assert np.isnan(comparison["p_value"])
    second["units"][0]["rheobase_pair"][0] = np.nan
    comparison = compare_ramp_groups(first, second)
    assert comparison["second"]["n"] == 0 and np.isnan(comparison["second"]["mean_pA"])


def test_rheobase_and_change_figures_are_separate():
    result = result_for(records())
    for choice in plots.figure_choices(result):
        if choice["kind"] not in {"rheobase", "ramp_compare"}:
            continue
        fig = plots.make_figure(result, choice)
        assert len(fig.axes) == 1
        label = fig.axes[0].get_ylabel()
        if choice["kind"] == "rheobase":
            assert "Reviewed ramp rheobase" in label and "Change" not in label
        else:
            assert "Change in ramp rheobase" in label and "POST − PRE" in label
            assert "Mann–Whitney" in fig._suptitle.get_text()
        fig.clear()


def test_comparison_exports_include_cells_statistics_hdf5_and_figures(tmp_path, monkeypatch):
    result = result_for(records())
    choices = [c for c in plots.figure_choices(result) if c["kind"] == "ramp_compare"]
    # Exercise the actual batch comparison route without loading synthetic raw sweeps.
    monkeypatch.setattr(plots, "figure_choices", lambda result: choices)
    folder = plots.save_group_results(result, tmp_path, save_figures=True)
    statistics = pd.read_csv(folder/"ramp_comparisons.csv")
    cells = pd.read_csv(folder/"ramp_comparison_cells.csv")
    assert len(statistics) == 2 and len(cells) == 12
    np.testing.assert_allclose(statistics["p_value"], .1)
    np.testing.assert_allclose(cells["delta_pA"], cells["comparison_pA"]-cells["pre_pA"])
    assert len(list(folder.rglob("*ramp_compare.png"))) == 2
    assert len(list(folder.rglob("*ramp_compare.svg"))) == 2
    with h5py.File(folder/"group_results.h5") as handle:
        assert len(_read_node(handle["ramp_comparisons"])) == 2


def test_gui_compare_selectors_filter_and_invalidate_only_with_intrinsic_results(app):
    window = InfusionGroupWindow()
    try:
        window.analysis_ready(result_for(records()))
        assert window.ramp_compare_first.count() == 4 and window.ramp_compare_second.count() == 1
        result = window.results["intrinsic"]
        a, b = window.ramp_compare_first.currentData(), window.ramp_compare_second.currentData()
        assert compatible_ramp_groups(result["groups"][a], result["groups"][b])
        assert "ramp_compare" in window.figures
        assert all(window.selectors["ramp"].itemData(i)["kind"] == "rheobase"
                   for i in range(window.selectors["ramp"].count()))
        figure = window.figures["ramp_compare"]
        window.invalidate(categories={"infusion"})
        assert window.figures["ramp_compare"] is figure
        window.invalidate(categories={"intrinsic"})
        assert window.ramp_compare_first.count() == window.ramp_compare_second.count() == 0
        assert "ramp_compare" not in window.figures
    finally:
        dispose(window)


def test_dock_workspace_scroll_reaches_bottom_and_preserves_panel_controls(app, tmp_path):
    window = QWidget()
    layout = QVBoxLayout(window)
    for index in range(5):
        panel = QGroupBox(f"Panel {index}")
        panel.setMinimumHeight(180)
        QVBoxLayout(panel).addWidget(QLabel(f"Panel content {index}"))
        layout.addWidget(panel)
    settings = GroupSettings(QSettings(str(tmp_path/"scroll.ini"), QSettings.IniFormat))
    host = dockify(layout, settings, "scroll_test")
    try:
        window.resize(550, 400)
        window.show()
        app.processEvents()
        scroll = host.scroll_area
        bar = scroll.verticalScrollBar()
        assert window.height() <= 450 and bar.maximum() > 0
        bar.setValue(bar.maximum())
        app.processEvents()
        last = host.docks[-1]
        bottom = last.mapTo(scroll.viewport(), QPoint(0, last.height())).y()
        assert 0 < bottom <= scroll.viewport().height()+2
        host.docks[0].hide()
        app.processEvents()
        assert not host.docks[0].isVisible()
        host.reset_layout()
        app.processEvents()
        assert all(dock.isVisible() for dock in host.docks)
    finally:
        dispose(window)

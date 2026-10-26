"""Actionable revision conflicts before group analysis or movement QC starts."""
from copy import deepcopy

import pytest
from PyQt5.QtCore import Qt

from sippylab_analysis import infusion_group as analysis
from sippylab_analysis.infusion_dataset import save_dataset
from sippylab_analysis.infusion_group import (
    read_catalog, validate_selection, category_selection_rows, RevisionSelectionError)
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_membership import GroupExclusions
from sippylab_analysis.infusion_group_movement import MOVEMENT_TYPES, review_signature
from test_infusion_batch import app
from test_infusion_categories import dispose
from test_infusion_group import metadata, saved_dataset
from test_infusion_workflow import acquisition


@pytest.mark.parametrize("category,columns", [("infusion", (0, 1)), ("intrinsic", (2, 2)), ("movement", (3, 3))])
def test_gui_reports_and_highlights_selected_versions_before_worker(app, saved_dataset, tmp_path, monkeypatch,
                                                                  category, columns):
    dataset, first_path = saved_dataset
    second_path = save_dataset(dataset, tmp_path / "second_revision")
    rows = read_catalog([first_path, second_path])
    window = InfusionGroupWindow()
    errors, jobs, review_reads = [], [], []
    monkeypatch.setattr(window, "show_error", errors.append)
    monkeypatch.setattr(window, "task", lambda function, ready: jobs.append(function))
    def reviews(row, parameters):
        review_reads.append(row)
        return {name: dict(status="approved", signature=review_signature(row, parameters)) for name in MOVEMENT_TYPES}
    monkeypatch.setattr(window.settings, "load_movement_reviews", reviews)
    try:
        window.catalog_ready(rows)
        window.table.item(0, columns[0]).setCheckState(Qt.Checked)
        window.table.item(1, columns[1]).setCheckState(Qt.Checked)
        window.datasets_box.setChecked(False)
        review_reads.clear()
        window.analyze(category=category)
        assert not jobs and not review_reads and window.worker is None
        assert window.datasets_box.isChecked() and window._revision_conflict_rows == (0, 1)
        assert len(errors) == 1 and "Traceback" not in errors[0]
        assert "Row 1:" in errors[0] and "Row 2:" in errors[0]
        assert str(first_path) in errors[0] and str(second_path) in errors[0]
        assert "uncheck Vm, LFP, Ramp and Movement" in errors[0]
        assert window.table.item(0, 0).background().color().name() == "#fff0c2"
        assert window.table.item(1, 0).background().color().name() == "#fff0c2"
        for column in range(4):
            window.table.item(1, column).setCheckState(Qt.Unchecked)
        assert not window._revision_conflict_rows
        window.analyze(category=category)
        assert len(jobs) == 1 and len(errors) == 1
    finally:
        dispose(window)


def test_backend_revision_validation_precedes_lfp_ordering_and_loading(monkeypatch):
    first = metadata(source="MTH146_3_0040")
    second = dict(first, path="another_revision.h5")
    monkeypatch.setattr(analysis, "select_lfp_trials", lambda *args: pytest.fail("LFP selection ran before conflict validation"))
    monkeypatch.setattr(analysis, "load_dataset", lambda *args: pytest.fail("Conflicting data were loaded"))
    with pytest.raises(RevisionSelectionError) as raised:
        analysis.analyze_datasets([first, second], analysis_category="infusion",
                                 group_exclusions=GroupExclusions(excluded_mouse_ids=[first["mouse_id"]]))
    assert "MTH146_3_0040" in str(raised.value)
    assert "do not resolve duplicate saved versions" in str(raised.value)
    assert raised.value.row_indices == (0, 1)


def test_conflicts_list_all_selected_copies_and_preserve_original_row_numbers():
    rows = [dict(metadata(source="acquisition_a"), include_vm=False, include_lfp=False),
            metadata(source="acquisition_a"), metadata(source="acquisition_b"),
            dict(metadata(source="acquisition_a"), path="revision_a.h5"),
            dict(metadata(source="acquisition_b"), path="revision_b.h5")]
    with pytest.raises(RevisionSelectionError) as raised:
        validate_selection(rows)
    assert raised.value.row_indices == (1, 3, 2, 4)
    assert "Row 1:" not in str(raised.value)
    assert all(f"Row {i}:" in str(raised.value) for i in range(2, 6))


def test_category_preflight_preserves_independent_category_selections():
    first = dict(metadata(), include_ramp=False, include_movement=False)
    second = dict(first, path="ramp_revision.h5", include_vm=False, include_lfp=False, include_ramp=True)
    before = deepcopy([first, second])
    assert len(validate_selection(category_selection_rows([first, second], "infusion"))) == 1
    assert len(validate_selection(category_selection_rows([first, second], "intrinsic"))) == 1
    assert [first, second] == before

"""Tests for within-bin comparison p-value heatmaps, time-period controls, and 3-layer speedups."""
from copy import deepcopy
import time

import h5py
import numpy as np
import pytest
from matplotlib.colors import LogNorm
from PyQt5.QtCore import QSettings
from scipy.signal import periodogram
from scipy.stats import mannwhitneyu, wilcoxon

from sippylab_analysis.infusion_dataset import add_session, load_dataset, load_sessions_slice, save_dataset
from sippylab_analysis.infusion_group import (
    GroupParameters,
    analyze_datasets,
    read_catalog,
    spectral_series,
)
from sippylab_analysis.infusion_group_cache import SessionAnalysisCache, session_revision_key
from sippylab_analysis.infusion_group_fp import FPAnalysisParameters, compare_fp_groups
from sippylab_analysis.infusion_group_fp_plots import (
    fp_compare_figure,
    fp_group_timecourse_figure,
)
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_group_movement import (
    MOVEMENT_TYPES,
    MovementGroupParameters,
    MovementParameters,
    review_signature,
)
from sippylab_analysis.infusion_group_plots import (
    DEFAULT_COMPARE_STAT_BINS,
    DEFAULT_TIME_RANGES,
    binned_series_two_group_stats,
    make_figure,
)
from sippylab_analysis.infusion_pupil_comparison import comparison_figure as pupil_comparison_figure
from test_group_analysis_enhancements import dispose
from test_infusion_batch import app
from test_infusion_workflow import acquisition, aligned_session, dataset_for, ramp, ramp_rheobase


def _strip_and_cbar(fig):
    strips = [ax for ax in fig.axes if getattr(ax, "_is_pvalue_strip", False)]
    cbars = [ax for ax in fig.axes if getattr(ax, "_is_pvalue_colorbar", False)]
    return strips, cbars


def _assert_pvalue_colorbar(cax):
    cb = getattr(cax, "_colorbar", None)
    assert cb is not None
    assert isinstance(cb.norm, LogNorm)
    assert cb.norm.vmin == pytest.approx(0.001)
    assert cb.norm.vmax == pytest.approx(1.0)
    assert cb.cmap.name == "jet_r"
    ticks = list(cax.yaxis.get_majorticklocs())
    assert ticks == pytest.approx([0.001, 0.01, 0.05])
    labels = [t.get_text() for t in cax.get_yticklabels()]
    assert labels == ["0.001", "0.01", "0.05"]
    assert not cax.yaxis.get_minorticklocs().size


def test_binned_series_two_group_stats_unpaired_paired_and_range():
    x = np.array([-0.08, -0.06, -0.02, 0.01, 0.03, 0.06, 0.08])
    first = np.array([
        [1.0, 1.0, 2.0, 5.0, 5.0, 1.0, 1.0],
        [1.2, 1.2, 2.2, 5.5, 5.5, 1.2, 1.2],
        [0.8, 0.8, 1.8, 4.8, 4.8, 0.8, 0.8],
        [1.1, 1.1, 2.1, 5.2, 5.2, 1.1, 1.1],
    ])
    second = np.array([
        [1.0, 1.0, 2.0, 0.5, 0.5, 1.0, 1.0],
        [1.2, 1.2, 2.2, 0.2, 0.2, 1.2, 1.2],
        [0.8, 0.8, 1.8, 0.8, 0.8, 0.8, 0.8],
        [1.1, 1.1, 2.1, 0.4, 0.4, 1.1, 1.1],
    ])

    stats = binned_series_two_group_stats(x, first, second, bin_width=0.05, paired=False, anchor=0.0)
    assert np.allclose(stats["edges"], [-0.10, -0.05, 0.00, 0.05, 0.10])
    exp_p = float(mannwhitneyu(first[:, 3:5].mean(axis=1), second[:, 3:5].mean(axis=1), alternative="two-sided").pvalue)
    assert stats["p_values"][2] == pytest.approx(exp_p)
    assert stats["p_values"][2] < 0.05
    assert stats["p_values"][0] == pytest.approx(1.0)
    assert stats["n_valid"] == 4
    assert stats["n_sig_05"] == 1

    first_nan = first.copy()
    first_nan[:, 0:2] = np.nan
    paired_stats = binned_series_two_group_stats(
        x, first_nan, second, bin_width=0.05, paired=True, anchor=0.0, x_range=(-0.05, 0.10)
    )
    assert np.allclose(paired_stats["edges"], [-0.05, 0.00, 0.05, 0.10])
    assert paired_stats["p_values"][0] == pytest.approx(1.0)
    exp_w = float(wilcoxon(first_nan[:, 3:5].mean(axis=1), second[:, 3:5].mean(axis=1), alternative="two-sided").pvalue)
    assert paired_stats["p_values"][1] == pytest.approx(exp_w)


def _save_synthetic_mouse(acq, out_dir, mouse_id, treatment, dose_mg_kg, *, vm_shift=0.0, lfp_scale=1.0):
    sess = aligned_session(acq)
    sess["metadata"]["treatment"] = treatment
    sess["metadata"]["dose_mg_kg"] = str(dose_mg_kg)
    sess["metadata"]["source_recording_id"] = f"{mouse_id}_rec1"
    fs = float(sess["wavesurfer"]["sampling_rate_hz"])
    n = len(sess["wavesurfer"]["vm_mV"])
    t = np.arange(n, dtype=float) / fs
    onset = float(sess["infusions"]["measured_WS"]["onset_s"][0])
    offset = float(sess["infusions"]["measured_WS"]["offset_s"][0])
    vm = -68.0 + 0.4 * np.sin(2 * np.pi * 2.0 * t) + vm_shift * (t >= offset)
    lfp = lfp_scale * (2.5 * np.sin(2 * np.pi * 4.0 * t) + 0.8 * np.sin(2 * np.pi * 9.0 * t))
    sess["wavesurfer"]["vm_mV"] = vm
    sess["wavesurfer"]["lfp_uV"] = lfp
    if "analysis_data" in sess and "wavesurfer" in sess["analysis_data"]:
        sess["analysis_data"]["wavesurfer"]["vm_mV"] = vm.copy()
        sess["analysis_data"]["wavesurfer"]["lfp_uV"] = lfp.copy()
    ds = dataset_for(sess)
    ds["metadata"]["mouse_information"]["mouse_id"] = mouse_id
    ds["cells"]["4"]["metadata"]["cell_type"] = "D1"
    ds["cells"]["4"]["metadata"]["brain_regions"] = {"whole_cell": "DLS", "lfp": "RSC"}
    sub = out_dir / mouse_id
    sub.mkdir(parents=True, exist_ok=True)
    return save_dataset(ds, sub)


def _build_two_group_result(acq, tmp_path):
    paths = [
        _save_synthetic_mouse(acq, tmp_path, "M1", "Saline", 0.0, vm_shift=0.0, lfp_scale=1.0),
        _save_synthetic_mouse(acq, tmp_path, "M2", "Saline", 0.0, vm_shift=0.2, lfp_scale=1.1),
        _save_synthetic_mouse(acq, tmp_path, "M3", "Cocaine", 20.0, vm_shift=5.5, lfp_scale=4.0),
        _save_synthetic_mouse(acq, tmp_path, "M4", "Cocaine", 20.0, vm_shift=6.0, lfp_scale=4.5),
    ]
    mp = MovementParameters()
    mgp = MovementGroupParameters(min_events_per_unit_period=1)
    gp = GroupParameters(
        pre_start_s=-20.0, pre_end_s=0.0, post_start_s=0.0, post_end_s=20.0,
        interval_s=5.0, moving_window_s=6.0, moving_step_s=2.0,
        movement_interval_s=5.0, spectral_window_s=2.0, spectral_step_s=1.0,
    )
    rows = read_catalog([str(p) for p in paths])
    for r in rows:
        sig = review_signature(r, mp)
        r["movement_reviews"] = {name: dict(status="approved", signature=sig) for name in MOVEMENT_TYPES}
        r["include_vm"] = True
        r["include_lfp"] = True
        r["include_movement"] = True
        r["include_ramp"] = False

    result = analyze_datasets(rows, gp, movement_parameters=mp, movement_group_parameters=mgp)
    result["display_settings"] = dict(
        heatmaps={},
        interval_mode="absolute",
        time_ranges={k: dict(v) for k, v in DEFAULT_TIME_RANGES.items()},
        compare_stat_bins=dict(DEFAULT_COMPARE_STAT_BINS),
    )
    return result, rows


def test_all_compare_figures_render_pvalue_strips_colorbars_and_time_ranges(acquisition, tmp_path):
    result, _ = _build_two_group_result(acquisition, tmp_path)
    choices = make_figure.__globals__["figure_choices"](result)

    # 1. moving_compare (vm)
    vm_mov_sal = next(c for c in choices if c["kind"] == "moving" and c["signal"] == "vm" and c["treatment"] == "Saline" and c["region"] == "DLS")
    vm_mov_coc = next(c for c in choices if c["kind"] == "moving" and c["signal"] == "vm" and c["treatment"] == "Cocaine" and c["region"] == "DLS")
    mov_fig = make_figure(result, dict(kind="moving_compare", first=vm_mov_sal, second=vm_mov_coc))
    try:
        strips, cbars = _strip_and_cbar(mov_fig)
        assert len(strips) == 1 and len(cbars) == 1
        assert not getattr(mov_fig.axes[0], "_is_pvalue_strip", False)
        _assert_pvalue_colorbar(cbars[0])
    finally:
        mov_fig.clear()

    # 2. bins_compare (vm)
    vm_bin_sal = next(c for c in choices if c["kind"] == "bins" and c["signal"] == "vm" and c["metric"] == "mean" and c["treatment"] == "Saline" and c["region"] == "DLS")
    vm_bin_coc = next(c for c in choices if c["kind"] == "bins" and c["signal"] == "vm" and c["metric"] == "mean" and c["treatment"] == "Cocaine" and c["region"] == "DLS")
    bin_fig = make_figure(result, dict(kind="bins_compare", first=vm_bin_sal, second=vm_bin_coc))
    try:
        strips, cbars = _strip_and_cbar(bin_fig)
        assert len(strips) == 1 and len(cbars) == 1
        _assert_pvalue_colorbar(cbars[0])
    finally:
        bin_fig.clear()

    # 3. power_series_compare & psd_compare with LFP (ScalarFormatter MUST NOT clobber colorbar ticks!)
    lfp_ps_sal = next(c for c in choices if c["kind"] == "power_series" and c["signal"] == "lfp" and c["treatment"] == "Saline")
    lfp_ps_coc = next(c for c in choices if c["kind"] == "power_series" and c["signal"] == "lfp" and c["treatment"] == "Cocaine")
    ps_fig = make_figure(result, dict(kind="power_series_compare", first=lfp_ps_sal, second=lfp_ps_coc, signal="lfp"))
    try:
        strips, cbars = _strip_and_cbar(ps_fig)
        assert len(strips) == 1 and len(cbars) == 1
        _assert_pvalue_colorbar(cbars[0])
    finally:
        ps_fig.clear()

    lfp_psd_sal = next(c for c in choices if c["kind"] == "psd" and c["signal"] == "lfp" and c["treatment"] == "Saline")
    lfp_psd_coc = next(c for c in choices if c["kind"] == "psd" and c["signal"] == "lfp" and c["treatment"] == "Cocaine")
    psd_fig = make_figure(result, dict(kind="psd_compare", first=lfp_psd_sal, second=lfp_psd_coc, signal="lfp"))
    try:
        strips, cbars = _strip_and_cbar(psd_fig)
        assert len(strips) == 2 and len(cbars) == 1
        _assert_pvalue_colorbar(cbars[0])
    finally:
        psd_fig.clear()

    # 4. movement_bins_compare
    mb_sal = next(c for c in choices if c["kind"] == "movement_bins" and c["movement_type"] == "whisker" and c["treatment"] == "Saline")
    mb_coc = next(c for c in choices if c["kind"] == "movement_bins" and c["movement_type"] == "whisker" and c["treatment"] == "Cocaine")
    mb_fig = make_figure(result, dict(kind="movement_bins_compare", first=mb_sal, second=mb_coc))
    try:
        strips, cbars = _strip_and_cbar(mb_fig)
        assert len(strips) == 1 and len(cbars) == 1
        _assert_pvalue_colorbar(cbars[0])
    finally:
        mb_fig.clear()

    # 5. Time range clipping affects xlim without mutating underlying result arrays
    clipped = deepcopy(result)
    clipped["display_settings"]["time_ranges"]["vm"] = {"full": False, "start_s": -5.0, "end_s": 12.0}
    clipped["display_settings"]["time_ranges"]["intervals"] = {"full": False, "start_s": -10.0, "end_s": 15.0}
    clipped["display_settings"]["time_ranges"]["power"] = {"full": False, "start_s": -8.0, "end_s": 18.0}
    clipped["display_settings"]["compare_stat_bins"]["moving"] = 2.5

    mov_c = make_figure(clipped, dict(kind="moving_compare", first=vm_mov_sal, second=vm_mov_coc))
    try:
        assert mov_c.axes[0].get_xlim() == pytest.approx((-5.0, 12.0))
        strips, _ = _strip_and_cbar(mov_c)
        assert strips[0].get_xlim() == pytest.approx((-5.0, 12.0))
        assert "2.5-s stat bins" in (mov_c._suptitle.get_text() if mov_c._suptitle else "")
    finally:
        mov_c.clear()

    single_bin = make_figure(clipped, vm_bin_sal)
    try:
        assert single_bin.axes[0].get_xlim() == pytest.approx((-10.0, 15.0))
    finally:
        single_bin.clear()

    single_ps = make_figure(clipped, lfp_ps_sal)
    try:
        assert single_ps.axes[0].get_xlim() == pytest.approx((-8.0, 18.0))
    finally:
        single_ps.clear()


def test_fp_and_pupil_compare_figures_include_pvalue_strips_and_time_ranges():
    params = FPAnalysisParameters()
    t = np.arange(-20.0, 40.0, 0.5)
    u_a = [
        {"mouse_id": "M1", "trace": np.zeros_like(t), "bins": np.zeros(5), "pre_mean": 0.0, "post_mean": 0.1, "delta_mean": 0.1, "session_count": 1},
        {"mouse_id": "M2", "trace": np.full_like(t, 0.1), "bins": np.zeros(5), "pre_mean": 0.0, "post_mean": 0.1, "delta_mean": 0.1, "session_count": 1},
        {"mouse_id": "M3", "trace": np.full_like(t, -0.1), "bins": np.zeros(5), "pre_mean": 0.0, "post_mean": -0.1, "delta_mean": -0.1, "session_count": 1},
    ]
    u_b = [
        {"mouse_id": "M4", "trace": np.where(t >= 5.0, 5.0, 0.0), "bins": np.zeros(5), "pre_mean": 0.0, "post_mean": 5.0, "delta_mean": 5.0, "session_count": 1},
        {"mouse_id": "M5", "trace": np.where(t >= 5.0, 5.5, 0.1), "bins": np.zeros(5), "pre_mean": 0.0, "post_mean": 5.5, "delta_mean": 5.5, "session_count": 1},
        {"mouse_id": "M6", "trace": np.where(t >= 5.0, 4.8, -0.1), "bins": np.zeros(5), "pre_mean": 0.0, "post_mean": 4.8, "delta_mean": 4.8, "session_count": 1},
    ]
    ga = dict(
        title="Saline", fp_color="green", virus="GRAB", fp_region="DLS", treatment="Saline", dose_mg_kg=0.0,
        signal_metric="z", output_hz=2.0, time_s=t, mean=np.mean([u["trace"] for u in u_a], axis=0),
        sem=np.std([u["trace"] for u in u_a], axis=0, ddof=1) / np.sqrt(3), n_mice=np.full(len(t), 3),
        units=u_a, mouse_count=3, session_count=3, bin_centers_s=np.arange(5) * 5.0,
        bin_mean=np.zeros(5), bin_sem=np.zeros(5), bin_n=np.full(5, 3), pre_post_stats=dict(p_value=0.5),
    )
    gb = dict(
        title="Cocaine", fp_color="green", virus="GRAB", fp_region="DLS", treatment="Cocaine", dose_mg_kg=20.0,
        signal_metric="z", output_hz=2.0, time_s=t, mean=np.mean([u["trace"] for u in u_b], axis=0),
        sem=np.std([u["trace"] for u in u_b], axis=0, ddof=1) / np.sqrt(3), n_mice=np.full(len(t), 3),
        units=u_b, mouse_count=3, session_count=3, bin_centers_s=np.arange(5) * 5.0,
        bin_mean=np.zeros(5), bin_sem=np.zeros(5), bin_n=np.full(5, 3), pre_post_stats=dict(p_value=0.05),
    )
    comp = compare_fp_groups(ga, gb, params)

    fig_fp = fp_compare_figure(comp, params, stat_bin_s=5.0, time_range=(-10.0, 25.0))
    try:
        strips, cbars = _strip_and_cbar(fig_fp)
        assert len(strips) == 1 and len(cbars) == 1
        _assert_pvalue_colorbar(cbars[0])
        assert fig_fp.axes[0].get_xlim() == pytest.approx((-10.0, 25.0))
        assert fig_fp.axes[1].get_xlim() == pytest.approx((-10.0, 25.0))
    finally:
        fig_fp.clear()

    fig_tc = fp_group_timecourse_figure(gb, params, time_range=(-5.0, 20.0))
    try:
        assert fig_tc.axes[0].get_xlim() == pytest.approx((-5.0, 20.0))
    finally:
        fig_tc.clear()

    starts = np.arange(-10.0, 20.0, 5.0)
    ends = starts + 5.0
    p_res = dict(
        parameters=dict(cocaine_dose_mg_kg=20.0, saline_dose_mg_kg=0.0, interval_s=5.0, min_coverage=0.8),
        pairs=[],
        group=dict(
            start_s=starts, end_s=ends, time_s=0.5 * (starts + ends),
            mean_difference_z=np.array([0.0, 0.0, 1.5, 2.0, 1.8, 1.0]),
            sem_difference_z=np.full(6, 0.2),
            n_mice=np.full(6, 4),
            p_value=np.array([0.8, 0.7, 0.02, 0.005, 0.01, 0.04]),
            post_p_value=0.01, post_test_status="ok",
            mouse_ids=["M1", "M2", "M3", "M4"],
            differences_z=np.ones((4, 6)),
        ),
    )
    p_fig = pupil_comparison_figure(p_res, mouse_id=None, time_range=(-5.0, 15.0))
    try:
        strips, cbars = _strip_and_cbar(p_fig)
        assert len(strips) == 1 and len(cbars) == 1
        _assert_pvalue_colorbar(cbars[0])
        assert not getattr(p_fig.axes[0], "_is_pvalue_strip", False)
        assert p_fig.axes[0].get_xlim() == pytest.approx((-5.0, 15.0))
    finally:
        p_fig.clear()


def test_gui_time_range_and_stat_bin_controls_persist_and_refresh_without_rerunning(acquisition, tmp_path, app, monkeypatch):
    ini = tmp_path / "settings.ini"
    win = InfusionGroupWindow(QSettings(str(ini), QSettings.IniFormat))
    try:
        assert win.compare_stat_bin_spins["movement_trace"].value() == pytest.approx(0.05)
        assert win.compare_stat_bin_spins["movement_bins"].value() == pytest.approx(5.0)
        assert win.compare_stat_bin_spins["bins"].value() == pytest.approx(5.0)
        assert win.compare_stat_bin_spins["moving"].value() == pytest.approx(5.0)
        assert win.compare_stat_bin_spins["power_series"].value() == pytest.approx(5.0)
        assert win.compare_stat_bin_spins["psd"].value() == pytest.approx(1.0)
        assert win.fp_controller.stat_bin_s.value() == pytest.approx(5.0)
        for key in ("movement_results", "movement_rates", "intervals", "vm"):
            assert win.tab_time_controls[key]["full"].isChecked()
            assert not win.tab_time_controls[key]["start"].isEnabled()
            assert not win.tab_time_controls[key]["end"].isEnabled()

        # finished() must preserve disabled state when Full range is checked
        win.finished()
        for key in ("movement_results", "movement_rates", "intervals", "vm"):
            assert not win.tab_time_controls[key]["start"].isEnabled()
        assert not win.fp_controller.time_start.isEnabled()
        assert not win.pupil_comparison.time_start.isEnabled()

        # Edit controls & verify persistence
        win.tab_time_controls["vm"]["full"].setChecked(False)
        assert win.tab_time_controls["vm"]["start"].isEnabled()
        win.tab_time_controls["vm"]["start"].setValue(-12.5)
        win.tab_time_controls["vm"]["end"].setValue(45.0)
        win.compare_stat_bin_spins["movement_trace"].setValue(0.10)
        win.compare_stat_bin_spins["moving"].setValue(2.5)
        win.fp_controller.time_full.setChecked(False)
        win.fp_controller.time_start.setValue(-8.0)
        win.fp_controller.time_end.setValue(30.0)
        win.fp_controller.stat_bin_s.setValue(2.0)

        win2 = InfusionGroupWindow(QSettings(str(ini), QSettings.IniFormat))
        try:
            assert not win2.tab_time_controls["vm"]["full"].isChecked()
            assert win2.tab_time_controls["vm"]["start"].isEnabled()
            assert win2.tab_time_controls["vm"]["start"].value() == pytest.approx(-12.5)
            assert win2.tab_time_controls["vm"]["end"].value() == pytest.approx(45.0)
            assert win2.compare_stat_bin_spins["movement_trace"].value() == pytest.approx(0.10)
            assert win2.compare_stat_bin_spins["moving"].value() == pytest.approx(2.5)
            assert not win2.fp_controller.time_full.isChecked()
            assert win2.fp_controller.time_start.value() == pytest.approx(-8.0)
            assert win2.fp_controller.time_end.value() == pytest.approx(30.0)
            assert win2.fp_controller.stat_bin_s.value() == pytest.approx(2.0)
        finally:
            dispose(win2)

        result, _ = _build_two_group_result(acquisition, tmp_path)
        win.results["infusion"] = deepcopy(result)
        win.result = win.results["infusion"]
        calls = []
        monkeypatch.setattr("sippylab_analysis.infusion_group_gui.analyze_datasets", lambda *a, **kw: calls.append(1))
        choices = make_figure.__globals__["figure_choices"](result)
        vm_sal = next(c for c in choices if c["kind"] == "moving" and c["signal"] == "vm" and c["treatment"] == "Saline" and c["region"] == "DLS")
        vm_coc = next(c for c in choices if c["kind"] == "moving" and c["signal"] == "vm" and c["treatment"] == "Cocaine" and c["region"] == "DLS")
        win.moving_compare_first.blockSignals(True)
        win.moving_compare_second.blockSignals(True)
        win.moving_compare_first.addItem(vm_sal["title"], vm_sal)
        win.moving_compare_second.addItem(vm_coc["title"], vm_coc)
        win.moving_compare_first.setCurrentIndex(0)
        win.moving_compare_second.setCurrentIndex(0)
        win.moving_compare_first.blockSignals(False)
        win.moving_compare_second.blockSignals(False)

        win.tab_time_controls["vm"]["start"].setValue(-4.0)
        win.tab_time_controls["vm"]["end"].setValue(10.0)
        win.compare_stat_bin_spins["moving"].setValue(3.0)
        assert not calls
        assert "infusion" in win.results
        fig_live = win.figures["vm_compare"]
        assert fig_live.axes[0].get_xlim() == pytest.approx((-4.0, 10.0))
        assert "3-s stat bins" in (fig_live._suptitle.get_text() if fig_live._suptitle else "")
    finally:
        dispose(win)


def test_selective_hdf5_slice_skips_unselected_sessions_and_unneeded_nodes(acquisition, tmp_path, monkeypatch):
    sess_a = aligned_session(acquisition)
    sess_b = aligned_session(acquisition)
    sess_b["alignment"]["QC_status"] = "accepted"
    ds = dataset_for(sess_a)
    ds["cells"]["5"] = deepcopy(ds["cells"]["4"])
    ds["cells"]["5"]["metadata"]["raw_cell_id"] = "5"
    ds["cells"]["5"]["sessions"] = {}
    res = ramp_rheobase({"a": ramp(), "b": ramp(), "c": ramp()})
    add_session(ds, "5", "2026-09-14T16-00-00", sess_b, res, res)
    path = save_dataset(ds, tmp_path / "slice_out")

    full = load_dataset(path)
    sliced_inf = load_sessions_slice(path, [("4", "2026-09-14T15-03-20")], sections="infusion")
    assert set(sliced_inf["cells"].keys()) == {"4"}
    s1_full = full["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    s1_slice = sliced_inf["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    np.testing.assert_array_equal(s1_slice["wavesurfer"]["vm_mV"], s1_full["wavesurfer"]["vm_mV"])
    assert "video" not in s1_slice
    assert "ramps" not in s1_slice

    accessed = []
    orig_getitem = h5py.Group.__getitem__

    def _spy(self, key):
        accessed.append(f"{self.name}/{key}")
        return orig_getitem(self, key)

    monkeypatch.setattr(h5py.Group, "__getitem__", _spy)
    load_sessions_slice(path, [("4", "2026-09-14T15-03-20")], sections="infusion")
    assert not any("/cells/5" in p for p in accessed)
    assert not any("video" in p or "ramps" in p for p in accessed)

    accessed.clear()
    sliced_mqc = load_sessions_slice(path, [("4", "2026-09-14T15-03-20")], sections="movement_qc")
    s1_mqc = sliced_mqc["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    assert "vm_mV" not in s1_mqc["wavesurfer"]
    assert "lfp_uV" not in s1_mqc["wavesurfer"]
    assert not any("vm_mV" in p or "lfp_uV" in p for p in accessed)


def test_vectorized_spectral_series_matches_scipy_periodogram_exact():
    fs = 1000.0
    t = np.arange(0.0, 20.0, 1.0 / fs)
    signal = (
        4.0 * np.sin(2 * np.pi * 6.0 * t)
        + 2.5 * np.cos(2 * np.pi * 15.5 * t)
        + 0.3 * np.sin(2 * np.pi * 42.0 * t)
    )
    signal[9500:10000] = np.nan
    p = GroupParameters(
        spectral_window_s=2.0,
        spectral_step_s=0.5,
        vm_frequency_low_hz=0.5,
        vm_frequency_high_hz=100.0,
    )
    res = spectral_series(
        signal, fs, 5.0, [], dict(pre=(0.0, 5.0), post=(5.0, 20.0)), p, signal="vm"
    )
    times = res["time_s"]
    mat = res["psd"]

    for col_idx, center_rel in enumerate(times):
        center_abs = center_rel + 5.0
        half = p.spectral_window_s / 2.0
        lo = int(round((center_abs - half) * fs))
        hi = lo + int(round(p.spectral_window_s * fs))
        chunk = signal[lo:hi]
        if not np.isfinite(chunk).all():
            assert not np.isfinite(mat[:, col_idx]).any()
        else:
            f_ref, p_ref = periodogram(chunk, fs=fs, window="hann", detrend="constant", scaling="density")
            mask = (f_ref >= p.vm_frequency_low_hz - 1e-12) & (f_ref <= p.vm_frequency_high_hz + 1e-12)
            np.testing.assert_allclose(mat[:, col_idx], p_ref[mask], rtol=1e-10, atol=1e-12)


def test_session_analysis_cache_hits_and_invalidation(acquisition, tmp_path):
    path = _save_synthetic_mouse(acquisition, tmp_path, "M_CACHE", "Cocaine", 20.0)
    row = read_catalog([str(path)])[0]
    row["include_vm"] = True
    row["include_lfp"] = False
    row["include_movement"] = False
    row["include_ramp"] = False

    cache = SessionAnalysisCache()
    gp = GroupParameters(spectral_window_s=2.0, spectral_step_s=1.0, moving_window_s=5.0, moving_step_s=1.0)
    analyze_datasets([row], gp, analysis_category="infusion", cache=cache)
    assert len(cache.sessions) >= 1 and len(cache.stft) >= 1
    misses_after_run1 = cache.stats["misses"]

    gp2 = GroupParameters(spectral_window_s=2.0, spectral_step_s=1.0, moving_window_s=10.0, moving_step_s=2.0, interval_s=10.0)
    hits_before = cache.stats["hits"]
    analyze_datasets([row], gp2, analysis_category="infusion", cache=cache)
    assert cache.stats["hits"] > hits_before
    assert cache.stats["misses"] == misses_after_run1

    # Bump source file mtime to force revision change -> cache miss & reload
    time.sleep(0.02)
    with h5py.File(path, "a") as handle:
        handle.attrs["cache_bump"] = 1
    row_updated = read_catalog([str(path)])[0]
    assert session_revision_key(row_updated) != session_revision_key(row)
    row_updated["include_vm"] = True
    analyze_datasets([row_updated], gp2, analysis_category="infusion", cache=cache)
    assert cache.stats["misses"] > misses_after_run1

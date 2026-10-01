import numpy as np
import pandas as pd
import pytest
import matplotlib.pyplot as plt
from pathlib import Path

from sippylab_analysis.gonogo_comparison import (
    _draw_pvalue_strip,
    _path_safe_output_base,
    compute_runtime_metrics,
    comparison_output_base,
    heatmap_long_dataframe,
    heatmap_matrices,
    heatmap_row_dataframe,
    prepare_comparison,
    representative_trials,
    run_manual_comparison,
)
from sippylab_analysis.aligned_comparison import aligned_output_base


FS = 1000
BASELINE = 1.0
TIME = np.arange(3001) / FS - BASELINE


def test_step9_movement_filename_contains_selected_tone_signal():
    group_a = {
        'filters': {'Behavior_Category': 'Expert'}, 'outcome': 'Hit'}
    group_b = {
        'filters': {'Behavior_Category': 'Expert'}, 'outcome': 'Miss'}
    assert aligned_output_base(
        'Whole-cell', group_a, group_b, 4, 5, 'MovTone_Pupil') == (
            'Vm_exp_Hit_4_exp_Miss_5_MovTone_Pupil')


def _trials(level, n=5, slope=0.0):
    response = level + slope * TIME
    response = np.where(TIME >= 0, response, 0.0)
    return [response + i * 0.01 for i in range(n)]


def _row(mouse, cell, ctype, group, region, hit=5, miss=5, fa=5, cr=5,
         catch_hit=5, catch_miss=5, level=1.0):
    outcomes = {
        "Hit": _trials(level, hit), "Miss": _trials(level / 2, miss),
        "Timeout": _trials(-level, fa),
        "CorrectRejection": _trials(-level / 2, cr),
        "CatchHit": _trials(level / 3, catch_hit),
        "CatchMiss": _trials(-level / 3, catch_miss),
    }
    row = {
        "Mouse_ID": mouse, "Cell_counter": cell, "Cell_type": ctype,
        "Behavior_Category": group, "Brain_Region": region,
        "Go_Frequency": "5.6 kHz", "NoGo_Frequency": "11 kHz",
        "freq_counts": {
            "Hit": {"5.6 kHz": hit}, "Miss": {"5.6 kHz": miss},
            "Timeout": {"11 kHz": fa},
            "CorrectRejection": {"11 kHz": cr},
        },
    }
    for key, values in outcomes.items():
        row[f"Vm_{key}_all"] = values
        row[f"LFP_{key}_all"] = [v * 0.1 for v in values]
        row[f"Lick_{key}_all"] = [np.zeros_like(v) for v in values]
        row[f"{key}_trial"] = len(values)
    return row


@pytest.fixture
def pooled():
    return pd.DataFrame([
        _row("M1", 1, "D1", "Expert", "A1", level=1.0),
        _row("M1", 2, "D1", "Expert", "A1", miss=2, level=1.3),
        _row("M2", 1, "D2", "Expert", "A1", level=2.0),
        _row("M3", 1, "D2", "Naive", "A2", level=3.0),
    ])


def _group(cell_type, behavior, outcome):
    return {"cell_type": cell_type, "behavioral_group": behavior,
            "outcome": outcome}


def test_independent_whole_cell_comparison_and_identical_rejection(pooled):
    a = _group("D1", "Expert", "Hit")
    b = _group("D2", "Expert", "Hit")
    result = prepare_comparison(
        pooled, signal="Whole-cell", lfp_region="", group_a=a, group_b=b,
        timebin_test="Mann-Whitney", metric_test="None", min_trials=5,
        fs=FS, baseline_sec=BASELINE)
    assert [s.sample_id for s in result["time_a"]] == ["M1:1", "M1:2"]
    assert [s.sample_id for s in result["time_b"]] == ["M2:1"]
    with pytest.raises(ValueError, match="identical"):
        prepare_comparison(
            pooled, signal="Whole-cell", lfp_region="", group_a=a, group_b=a,
            timebin_test="None", metric_test="None", min_trials=5,
            fs=FS, baseline_sec=BASELINE)


def test_wilcoxon_keeps_exact_cells_and_requires_both_outcomes(pooled):
    result = prepare_comparison(
        pooled, signal="Whole-cell", lfp_region="",
        group_a=_group("D1", "Expert", "Hit"),
        group_b=_group("D1", "Expert", "Miss"),
        timebin_test="Wilcoxon", metric_test="Mann-Whitney", min_trials=5,
        fs=FS, baseline_sec=BASELINE)
    assert [s.sample_id for s in result["time_a"]] == ["M1:1"]
    assert [s.sample_id for s in result["time_b"]] == ["M1:1"]
    assert result["time_excluded"] == ["M1:2"]
    # The scalar test is independent and therefore keeps its own eligible sets.
    assert len(result["metric_a"]) == 2
    assert len(result["metric_b"]) == 1


def test_lfp_wilcoxon_pairs_by_mouse_and_has_no_cell_counter(pooled):
    result = prepare_comparison(
        pooled, signal="LFP", lfp_region="A1",
        group_a=_group("ignored", "Expert", "Hit"),
        group_b=_group("ignored", "Expert", "Miss"),
        timebin_test="Wilcoxon", metric_test="Wilcoxon", min_trials=5,
        fs=FS, baseline_sec=BASELINE)
    assert [s.sample_id for s in result["time_a"]] == ["M1", "M2"]
    assert all(pd.isna(s.cell_counter) for s in result["time_a"])


def test_runtime_metrics_use_maximum_depolarization_and_custom_windows():
    trace = np.where(TIME >= 0, 2.0 + 3.0 * TIME, 0.0)
    metrics = compute_runtime_metrics(
        trace, TIME, baseline_window=(-0.2, 0.0),
        delta_window=(0.02, 0.05), slope_window=(0.02, 0.08),
        auc_window=(0.05, 0.15))
    delta_mask = (TIME >= 0.02) & (TIME < 0.05)
    assert metrics["Maximum depolarization"] == pytest.approx(
        np.max(trace[delta_mask]))
    assert metrics["Linear-regression slope"] == pytest.approx(3.0)
    expected = np.trapezoid(trace[(TIME >= 0.05) & (TIME < 0.15)],
                            TIME[(TIME >= 0.05) & (TIME < 0.15)])
    assert metrics["Baseline-subtracted AUC"] == pytest.approx(expected)
    with pytest.raises(ValueError, match="outside"):
        compute_runtime_metrics(trace, TIME, auc_window=(0.1, 2.1))


def test_heatmap_csv_exactly_matches_ordered_matrices(pooled):
    result = prepare_comparison(
        pooled, signal="Whole-cell", lfp_region="",
        group_a=_group("D1", "Expert", "Hit"),
        group_b=_group("D2", "Expert", "Hit"),
        timebin_test="None", metric_test="None", min_trials=5,
        fs=FS, baseline_sec=BASELINE)
    sa, sb, ma, mb = heatmap_matrices(result, "None")
    long = heatmap_long_dataframe(sa, sb, ma, mb, result["time_s"])
    for panel, matrix in [("Group A", ma), ("Group B", mb)]:
        rebuilt = (long.loc[long.Panel == panel]
                   .pivot(index="Heatmap_Row", columns="Time_s",
                          values="Signal_Value").to_numpy())
        np.testing.assert_allclose(rebuilt, matrix)
    assert long.columns.tolist() == [
        "Panel", "Heatmap_Row", "Sample_ID", "Mouse_ID", "Cell_counter",
        "Cell_type", "Behavioral_Group", "Outcome", "Signal",
        "Brain_Region", "Time_s", "Signal_Value"]
    rows = heatmap_row_dataframe(sa, sb)
    assert len(rows) == len(sa) + len(sb)
    assert rows.columns.tolist() == [
        "Panel", "Heatmap_Row", "Mouse_ID", "Cell_counter", "Cell_type",
        "Behavioral_Group", "Outcome", "Signal", "Brain_Region",
        "Go_Tone_Frequency", "NoGo_Tone_Frequency"]
    assert set(rows["Go_Tone_Frequency"]) == {"5.6 kHz"}
    assert set(rows["NoGo_Tone_Frequency"]) == {"11 kHz"}


def test_manual_outputs_and_representative_trials(tmp_path, pooled):
    result = run_manual_comparison(
        pooled, signal="Whole-cell", lfp_region="RSC",
        group_a=_group("D1", "Expert", "Hit"),
        group_b=_group("D2", "Expert", "Hit"),
        timebin_test="None", metric_test="Mann-Whitney", min_trials=5,
        fs=FS, baseline_sec=BASELINE, save_dir=tmp_path,
        save_figures=False, save_svg=False, save_png=False, preview=False)
    assert all(pd.io.common.file_exists(p) for p in result["output_paths"])
    assert all("RSC" not in p for p in result["output_paths"])
    heatmap_rows = pd.read_csv(result["heatmap_csv"])
    assert len(heatmap_rows) == 3
    assert heatmap_rows.columns.tolist() == [
        "Panel", "Heatmap_Row", "Mouse_ID", "Cell_counter", "Cell_type",
        "Behavioral_Group", "Outcome", "Signal", "Brain_Region",
        "Go_Tone_Frequency", "NoGo_Tone_Frequency"]
    assert pd.read_csv(result["pvalue_csv"]).empty
    assert len(result["metric_csvs"]) == 3
    assert all(len(pd.read_csv(path)["Metric"].unique()) == 1
               for path in result["metric_csvs"])
    slope_csv = pd.read_csv(next(
        path for path in result["metric_csvs"]
        if "_slope_" in Path(path).name))
    assert set(slope_csv["Units"]) == {"V/s"}
    assert {path.name for path in map(Path, result["metric_csvs"])} == {
        "Vm_D1_exp_Hit_2_D2_exp_Hit_1_deltavm_20_50.csv",
        "Vm_D1_exp_Hit_2_D2_exp_Hit_1_slope_20_30.csv",
        "Vm_D1_exp_Hit_2_D2_exp_Hit_1_AUC_50_150.csv",
    }
    rep = representative_trials(
        pooled, signal="Whole-cell", lfp_region="", mouse_id="M1",
        cell_counter=1)
    assert set(rep) == {"Hit", "Miss", "False Alarm", "Correct Rejection"}
    assert all(len(v) >= 1 for v in rep.values())


def test_pvalue_strip_includes_legacy_log_colorbar():
    fig, (signal_ax, strip_ax) = plt.subplots(2, 1)
    pvalues = pd.DataFrame({
        "Time_s": [0.025, 0.075, 0.125, 0.175],
        "p_value": [0.001, 0.01, 0.05, 1.0],
    })
    try:
        colorbar = _draw_pvalue_strip(fig, signal_ax, strip_ax, pvalues)
        fig.canvas.draw()
        assert colorbar is not None
        assert colorbar.ax.get_title() == "p value"
        assert colorbar.norm.vmin == pytest.approx(0.001)
        assert colorbar.norm.vmax == pytest.approx(1.0)
        assert colorbar.get_ticks().tolist() == pytest.approx(
            [0.001, 0.01, 0.05])
        assert [tick.get_text() for tick in colorbar.ax.get_yticklabels()] == \
            ["0.001", "0.01", "0.05"]
        assert len(strip_ax.collections) == 1
    finally:
        plt.close(fig)


def test_windows_safe_csv_base_shortens_long_unc_output(monkeypatch):
    import sippylab_analysis.gonogo_comparison as comparison
    monkeypatch.setattr(comparison.os, "name", "nt")
    directory = "//server/share/" + "nested_directory/" * 8
    base = "Section2_Whole_cell_D1_Expert_Hit_vs_D2_Expert_Hit_" * 3
    shortened = _path_safe_output_base(directory, base, ".csv")
    assert len(comparison.os.path.join(directory, shortened + ".csv")) <= 259
    assert shortened != base


def test_windows_safe_output_preserves_requested_246_character_path(monkeypatch):
    import sippylab_analysis.gonogo_comparison as comparison
    monkeypatch.setattr(comparison.os, "name", "nt")
    directory = "C:\\" + "d" * 195
    base = "Vm_D1_exp_Hit_9_D2_exp_Hit_6_deltavm_50_250"
    full_path = comparison.os.path.join(directory, base + ".png")
    assert len(full_path) == 246
    assert _path_safe_output_base(directory, base, ".png") == base


def test_human_readable_output_base_uses_group_counts():
    assert comparison_output_base(
        "Whole-cell", "", _group("D1", "Expert", "Hit"),
        _group("D1", "Naive", "Hit"), 9, 7
    ) == "Vm_D1_exp_Hit_9_D1_nai_Hit_7"
    assert comparison_output_base(
        "Whole-cell", "", _group("D1", "Expert", "Hit"),
        _group("D1", "Expert", "Miss"), 5, 5
    ) == "Vm_D1_exp_Hit_5_D1_exp_Miss_5"
    assert comparison_output_base(
        "Whole-cell", "", _group("D1", "Expert", "False Alarm"),
        _group("D1", "Expert", "Correct Rejection"), 5, 6
    ) == "Vm_D1_exp_FA_5_D1_exp_CR_6"
    assert comparison_output_base(
        "LFP", "RSC", _group("ignored", "Expert", "Hit"),
        _group("ignored", "Naive", "Hit"), 4, 3
    ) == "LFP_exp_Hit_4_nai_Hit_3"


def test_lick_and_ap_panels_are_histograms_with_adjustable_bins(
        tmp_path, pooled, monkeypatch):
    import sippylab_analysis.gonogo_comparison as comparison
    seen_lick_bins, seen_ap_bins, captured = [], [], []

    def fake_lick(trials, **kwargs):
        seen_lick_bins.append(kwargs["bin_ms"])
        return np.array([0.0375, 0.1125]), np.array([0.2, 0.1]), len(trials), np.array([])

    def fake_ap(trials, cell_type, **kwargs):
        seen_ap_bins.append(kwargs["bin_ms"])
        return np.array([0.0375, 0.1125]), np.array([2.0, 1.0]), len(trials)

    monkeypatch.setattr(comparison, "first_lick_probability_psth", fake_lick)
    monkeypatch.setattr(comparison, "firing_rate_psth", fake_ap)
    monkeypatch.setattr(
        comparison, "save_figure_multi",
        lambda fig, save_dir, stem, **kwargs: captured.append((stem, fig)))
    monkeypatch.setattr(comparison.plt, "close", lambda fig: None)

    run_manual_comparison(
        pooled, signal="Whole-cell", lfp_region="",
        group_a=_group("D1", "Expert", "Hit"),
        group_b=_group("D2", "Expert", "Hit"),
        timebin_test="None", metric_test="None", min_trials=5,
        fs=FS, baseline_sec=BASELINE, event_bin_ms=75,
        save_dir=tmp_path, save_figures=False, save_svg=False,
        save_png=False, preview=False)

    assert seen_lick_bins and set(seen_lick_bins) == {75}
    assert seen_ap_bins and set(seen_ap_bins) == {75}
    trace_fig = next(fig for stem, fig in captured if stem.endswith("_traces"))
    assert len(trace_fig.axes[1].patches) > 0  # first-lick probability bars
    assert len(trace_fig.axes[2].patches) > 0  # AP-rate bars
    assert trace_fig.axes[0].get_ylabel() == "ΔVm (mV)"
    heatmap_fig = next(fig for stem, fig in captured if stem.endswith("_heatmap"))
    assert [ax.get_ylabel() for ax in heatmap_fig.axes[:2]] == ["Cell #", "Cell #"]
    assert all(tick.get_fontweight() == "bold"
               for tick in heatmap_fig.axes[0].get_xticklabels())
    metric_figs = [fig for stem, fig in captured
                   if stem.endswith(("_deltavm_20_50", "_slope_20_30", "_AUC_50_150"))]
    assert len(metric_figs) == 3
    assert [fig.axes[0].get_ylabel() for fig in metric_figs] == [
        "ΔVm (mV)", "Vm slope (V/s)", "Vm AUC (mV·s)"]
    assert metric_figs[0].axes[0].get_xlim() == pytest.approx((-0.5, 1.5))
    assert "window 20–50 ms" in metric_figs[0].axes[0].get_title()
    assert "Maximum ΔVm" in metric_figs[0].axes[0].get_title()
    plt.close(trace_fig)


def test_lfp_trace_and_metrics_use_microvolt_units(tmp_path, pooled, monkeypatch):
    import sippylab_analysis.gonogo_comparison as comparison
    captured = []
    monkeypatch.setattr(
        comparison, "save_figure_multi",
        lambda fig, save_dir, stem, **kwargs: captured.append((stem, fig)))
    monkeypatch.setattr(comparison.plt, "close", lambda fig: None)

    run_manual_comparison(
        pooled, signal="LFP", lfp_region="A1",
        group_a=_group("ignored", "Expert", "Hit"),
        group_b=_group("ignored", "Expert", "Miss"),
        timebin_test="None", metric_test="None", min_trials=5,
        fs=FS, baseline_sec=BASELINE, save_dir=tmp_path,
        save_figures=False, save_svg=False, save_png=False, preview=False)

    trace_fig = next(fig for stem, fig in captured if stem.endswith("_traces"))
    assert trace_fig.axes[0].get_ylabel() == "ΔLFP (µV)"
    heatmap_fig = next(fig for stem, fig in captured if stem.endswith("_heatmap"))
    assert [ax.get_ylabel() for ax in heatmap_fig.axes[:2]] == ["Mouse #", "Mouse #"]
    metric_figs = [fig for stem, fig in captured
                   if stem.endswith(("_dLFP_20_50", "_slope_20_30", "_AUC_50_150"))]
    assert [fig.axes[0].get_ylabel() for fig in metric_figs] == [
        "ΔLFP (µV)", "LFP slope (µV/s)", "LFP AUC (µV·s)"]

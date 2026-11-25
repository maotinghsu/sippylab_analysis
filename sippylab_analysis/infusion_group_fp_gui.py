"""Fiber Photometry controls and sub-tab preview controller for InfusionGroupWindow."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict

from PyQt5.QtCore import QSignalBlocker
from PyQt5.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .infusion_fp import BASELINE_WINDOW_MODES, BLEACH_MODELS
from .infusion_group_fp import FPAnalysisParameters, SIGNAL_METRICS, compare_fp_groups
from .infusion_group_fp_plots import (
    fp_compare_figure,
    fp_dual_channel_figure,
    fp_group_bins_figure,
    fp_group_timecourse_figure,
    fp_individual_figure,
    fp_movement_figure,
)


class FPAnalysisController:
    """Builds and coordinates the 5 Fiber Photometry sub-tabs inside InfusionGroupWindow."""

    def __init__(self, window):
        self.win = window
        self._restoring = False
        self.controls = []
        self._build_pages()
        self.restore(window.settings.load_fp())

    def _build_pages(self):
        w = self.win
        # 1. Shared FP parameters box at top of fp_individual (accessible before running)
        ind_layout = w.pages["fp_individual"]
        param_box = QGroupBox("Fiber photometry bleaching & window parameters")
        param_form = QFormLayout(param_box)

        self.bleach_model = QComboBox()
        for key, label, desc in BLEACH_MODELS:
            self.bleach_model.addItem(label, key)
            self.bleach_model.setItemData(self.bleach_model.count() - 1, desc, 3)
        param_form.addRow("Bleaching model", self.bleach_model)

        self.baseline_window = QComboBox()
        for key, label in BASELINE_WINDOW_MODES:
            self.baseline_window.addItem(label, key)
        param_form.addRow("Baseline window", self.baseline_window)

        self.signal_metric = QComboBox()
        for key, label in SIGNAL_METRICS:
            self.signal_metric.addItem(label, key)
        param_form.addRow("Display signal", self.signal_metric)

        def _spin(val, lo, hi, dec=2, suffix=" s"):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setSuffix(suffix)
            s.setValue(val)
            return s

        defaults = FPAnalysisParameters()
        base_row = QHBoxLayout()
        self.baseline_start = _spin(defaults.baseline_start_s, 0.0, 86400.0)
        self.baseline_end = _spin(defaults.baseline_end_s, 0.01, 86400.0)
        base_row.addWidget(QLabel("Manual start"))
        base_row.addWidget(self.baseline_start)
        base_row.addWidget(QLabel("end"))
        base_row.addWidget(self.baseline_end)
        param_form.addRow("Manual baseline", base_row)

        win_row = QHBoxLayout()
        self.pre_start = _spin(defaults.pre_start_s, -86400.0, -0.01)
        self.pre_end = _spin(defaults.pre_end_s, -86400.0, 0.0)
        self.post_start = _spin(defaults.post_start_s, 0.0, 86400.0)
        self.post_end = _spin(defaults.post_end_s, 0.01, 86400.0)
        for lbl, sp in (("PRE start", self.pre_start), ("end", self.pre_end),
                        ("POST start", self.post_start), ("end", self.post_end)):
            win_row.addWidget(QLabel(lbl))
            win_row.addWidget(sp)
        param_form.addRow("PRE / POST windows", win_row)

        extra_row = QHBoxLayout()
        self.smooth_s = _spin(defaults.smooth_s, 0.0, 600.0)
        self.bin_s = _spin(defaults.bin_s, 0.1, 3600.0)
        self.min_coverage = _spin(defaults.min_coverage * 100.0, 1.0, 100.0, dec=0, suffix=" %")
        self.xcorr_lag = _spin(defaults.xcorr_max_lag_s, 0.1, 300.0)
        for lbl, sp in (("Smooth", self.smooth_s), ("Bin width", self.bin_s),
                        ("Min coverage", self.min_coverage), ("X-corr max lag", self.xcorr_lag)):
            extra_row.addWidget(QLabel(lbl))
            extra_row.addWidget(sp)
        param_form.addRow("Display / bins / xcorr", extra_row)

        mov_row = QHBoxLayout()
        self.mov_pre = _spin(defaults.movement_pre_s, 0.05, 60.0)
        self.mov_post = _spin(defaults.movement_post_s, 0.05, 60.0)
        self.mov_base_start = _spin(defaults.movement_baseline_start_s, -60.0, -0.01)
        self.mov_base_end = _spin(defaults.movement_baseline_end_s, -60.0, 0.0)
        for lbl, sp in (("Pre", self.mov_pre), ("Post", self.mov_post),
                        ("Base start", self.mov_base_start), ("end", self.mov_base_end)):
            mov_row.addWidget(QLabel(lbl))
            mov_row.addWidget(sp)
        param_form.addRow("Movement FP epoch", mov_row)

        ind_layout.addWidget(param_box)

        self.ind_selector = QComboBox()
        self.ind_selector.setMinimumContentsLength(50)
        self.ind_selector.currentIndexChanged.connect(self.preview_individual)
        ind_layout.addWidget(self.ind_selector)
        ind_view = QVBoxLayout()
        ind_layout.addLayout(ind_view, 1)
        w.preview_layouts["fp_individual"] = ind_view

        # 2. Group time-course & bins
        grp_layout = w.pages["fp_group"]
        grp_bar = QHBoxLayout()
        self.grp_selector = QComboBox()
        self.grp_selector.setMinimumContentsLength(45)
        self.grp_view_mode = QComboBox()
        self.grp_view_mode.addItem("Continuous time-course (Mean ± SEM)", "timecourse")
        self.grp_view_mode.addItem("Fixed-interval bins + PRE/POST", "bins")
        grp_bar.addWidget(self.grp_selector, 1)
        grp_bar.addWidget(self.grp_view_mode)
        grp_layout.addLayout(grp_bar)
        self.grp_selector.currentIndexChanged.connect(self.preview_group)
        self.grp_view_mode.currentIndexChanged.connect(self.preview_group)
        grp_view = QVBoxLayout()
        grp_layout.addLayout(grp_view, 1)
        w.preview_layouts["fp_group"] = grp_view

        # 3. Compare groups
        cmp_layout = w.pages["fp_compare"]
        cmp_row = QHBoxLayout()
        self.cmp_first = QComboBox()
        self.cmp_second = QComboBox()
        cmp_row.addWidget(QLabel("Group A"))
        cmp_row.addWidget(self.cmp_first, 1)
        cmp_row.addWidget(QLabel("Group B"))
        cmp_row.addWidget(self.cmp_second, 1)
        cmp_layout.addLayout(cmp_row)
        self.cmp_first.currentIndexChanged.connect(self.preview_compare)
        self.cmp_second.currentIndexChanged.connect(self.preview_compare)
        cmp_view = QVBoxLayout()
        cmp_layout.addLayout(cmp_view, 1)
        w.preview_layouts["fp_compare"] = cmp_view

        # 4. Movement-aligned FP
        mov_layout = w.pages["fp_movement"]
        mov_layout.addWidget(QLabel("Movement-aligned FP (PRE / Early / Late stages for sessions with video & DLC tracking)."))
        self.mov_selector = QComboBox()
        self.mov_selector.setMinimumContentsLength(50)
        self.mov_selector.currentIndexChanged.connect(self.preview_movement)
        mov_layout.addWidget(self.mov_selector)
        mov_view = QVBoxLayout()
        mov_layout.addLayout(mov_view, 1)
        w.preview_layouts["fp_movement"] = mov_view

        # 5. Dual-channel (Red vs. Green)
        dual_layout = w.pages["fp_dual"]
        dual_layout.addWidget(QLabel("Simultaneous Red vs. Green overlay & PRE/POST lagged cross-correlation."))
        self.dual_selector = QComboBox()
        self.dual_selector.setMinimumContentsLength(50)
        self.dual_selector.currentIndexChanged.connect(self.preview_dual)
        dual_layout.addWidget(self.dual_selector)
        dual_view = QVBoxLayout()
        dual_layout.addLayout(dual_view, 1)
        w.preview_layouts["fp_dual"] = dual_view

        self.controls = [
            self.bleach_model, self.baseline_window, self.signal_metric,
            self.baseline_start, self.baseline_end, self.pre_start, self.pre_end,
            self.post_start, self.post_end, self.smooth_s, self.bin_s,
            self.min_coverage, self.xcorr_lag, self.mov_pre, self.mov_post,
            self.mov_base_start, self.mov_base_end,
            self.ind_selector, self.grp_selector, self.grp_view_mode,
            self.cmp_first, self.cmp_second, self.mov_selector, self.dual_selector,
        ]
        w.edit_controls.extend(self.controls)
        for ctrl in self.controls[:17]:
            if isinstance(ctrl, QComboBox):
                ctrl.currentIndexChanged.connect(self._on_param_changed)
            else:
                ctrl.valueChanged.connect(self._on_param_changed)
        self.baseline_window.currentIndexChanged.connect(self._update_baseline_enable)
        self._update_baseline_enable()

    def _update_baseline_enable(self, *_):
        manual = self.baseline_window.currentData() == "manual"
        self.baseline_start.setEnabled(manual)
        self.baseline_end.setEnabled(manual)

    def _on_param_changed(self, *_):
        if self._restoring:
            return
        try:
            p = self.parameters()
            p.validate()
            self.win.settings.save_fp(p)
        except ValueError:
            pass
        self.win.invalidate(categories={"fp"}, preserve_movement_qc=True)

    def parameters(self) -> FPAnalysisParameters:
        return FPAnalysisParameters(
            bleach_model=self.bleach_model.currentData(),
            baseline_window=self.baseline_window.currentData(),
            baseline_start_s=self.baseline_start.value(),
            baseline_end_s=self.baseline_end.value(),
            pre_start_s=self.pre_start.value(),
            pre_end_s=self.pre_end.value(),
            post_start_s=self.post_start.value(),
            post_end_s=self.post_end.value(),
            signal_metric=self.signal_metric.currentData(),
            smooth_s=self.smooth_s.value(),
            bin_s=self.bin_s.value(),
            min_coverage=self.min_coverage.value() / 100.0,
            movement_pre_s=self.mov_pre.value(),
            movement_post_s=self.mov_post.value(),
            movement_baseline_start_s=self.mov_base_start.value(),
            movement_baseline_end_s=self.mov_base_end.value(),
            xcorr_max_lag_s=self.xcorr_lag.value(),
        )

    def restore(self, params: FPAnalysisParameters):
        self._restoring = True
        try:
            self.bleach_model.setCurrentIndex(max(0, self.bleach_model.findData(params.bleach_model)))
            self.baseline_window.setCurrentIndex(max(0, self.baseline_window.findData(params.baseline_window)))
            self.signal_metric.setCurrentIndex(max(0, self.signal_metric.findData(params.signal_metric)))
            self.baseline_start.setValue(params.baseline_start_s)
            self.baseline_end.setValue(params.baseline_end_s)
            self.pre_start.setValue(params.pre_start_s)
            self.pre_end.setValue(params.pre_end_s)
            self.post_start.setValue(params.post_start_s)
            self.post_end.setValue(params.post_end_s)
            self.smooth_s.setValue(params.smooth_s)
            self.bin_s.setValue(params.bin_s)
            self.min_coverage.setValue(params.min_coverage * 100.0)
            self.xcorr_lag.setValue(params.xcorr_max_lag_s)
            self.mov_pre.setValue(params.movement_pre_s)
            self.mov_post.setValue(params.movement_post_s)
            self.mov_base_start.setValue(params.movement_baseline_start_s)
            self.mov_base_end.setValue(params.movement_baseline_end_s)
        finally:
            self._restoring = False
        self._update_baseline_enable()

    def clear(self):
        for combo in (self.ind_selector, self.grp_selector, self.cmp_first,
                      self.cmp_second, self.mov_selector, self.dual_selector):
            with QSignalBlocker(combo):
                combo.clear()
        for key in ("fp_individual", "fp_group", "fp_compare", "fp_movement", "fp_dual"):
            self.win.clear_preview(key)

    def populate(self, result: dict):
        with QSignalBlocker(self.ind_selector):
            self.ind_selector.clear()
            for idx, rec in enumerate(result["records"]):
                m = rec["metadata"]
                self.ind_selector.addItem(
                    f"{m['mouse_id']} | {m['session_id']} | {rec['fp_color'].upper()} ({rec['virus']} / {rec['fp_region']})",
                    idx,
                )
        with QSignalBlocker(self.grp_selector), QSignalBlocker(self.cmp_first), QSignalBlocker(self.cmp_second):
            self.grp_selector.clear()
            self.cmp_first.clear()
            self.cmp_second.clear()
            for idx, grp in enumerate(result["groups"]):
                label = f"{grp['title']} (n={grp['mouse_count']} mice, {grp['session_count']} sess)"
                self.grp_selector.addItem(label, idx)
                self.cmp_first.addItem(label, idx)
                self.cmp_second.addItem(label, idx)
            if self.cmp_second.count() > 1:
                self.cmp_second.setCurrentIndex(1)
        with QSignalBlocker(self.mov_selector):
            self.mov_selector.clear()
            for idx, mgrp in enumerate(result["movement_groups"]):
                self.mov_selector.addItem(mgrp["title"], idx)
        with QSignalBlocker(self.dual_selector):
            self.dual_selector.clear()
            for idx, dual in enumerate(result["dual_channels"]):
                self.dual_selector.addItem(dual["title"], idx)

        self.preview_individual()
        self.preview_group()
        self.preview_compare()
        self.preview_movement()
        self.preview_dual()

    def _result(self):
        return self.win.results.get("fp")

    def preview_individual(self, *_):
        res = self._result()
        idx = self.ind_selector.currentData()
        if res is None or idx is None or not 0 <= idx < len(res["records"]):
            return
        params = FPAnalysisParameters(**res["parameters"])
        fig = fp_individual_figure(res["records"][idx], params)
        self.win.show_figure("fp_individual", fig)

    def preview_group(self, *_):
        res = self._result()
        idx = self.grp_selector.currentData()
        if res is None or idx is None or not 0 <= idx < len(res["groups"]):
            return
        params = FPAnalysisParameters(**res["parameters"])
        grp = res["groups"][idx]
        fig = (fp_group_bins_figure(grp, params)
               if self.grp_view_mode.currentData() == "bins"
               else fp_group_timecourse_figure(grp, params))
        self.win.show_figure("fp_group", fig)

    def preview_compare(self, *_):
        res = self._result()
        ia, ib = self.cmp_first.currentData(), self.cmp_second.currentData()
        if res is None or ia is None or ib is None or ia == ib:
            self.win.clear_preview("fp_compare")
            return
        params = FPAnalysisParameters(**res["parameters"])
        try:
            comp = compare_fp_groups(res["groups"][ia], res["groups"][ib], params)
            self.win.show_figure("fp_compare", fp_compare_figure(comp, params))
        except ValueError as err:
            self.win.status.setText(str(err))

    def preview_movement(self, *_):
        res = self._result()
        idx = self.mov_selector.currentData()
        if res is None or idx is None or not 0 <= idx < len(res["movement_groups"]):
            return
        params = FPAnalysisParameters(**res["parameters"])
        self.win.show_figure("fp_movement", fp_movement_figure(res["movement_groups"][idx], params))

    def preview_dual(self, *_):
        res = self._result()
        idx = self.dual_selector.currentData()
        if res is None or idx is None or not 0 <= idx < len(res["dual_channels"]):
            return
        params = FPAnalysisParameters(**res["parameters"])
        self.win.show_figure("fp_dual", fp_dual_channel_figure(res["dual_channels"][idx], params))

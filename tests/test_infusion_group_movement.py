"""Synthetic, saved-clock checks for infusion movement analysis."""
from copy import deepcopy
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import h5py
import numpy as np
import pandas as pd
from PyQt5.QtCore import QSettings

from sippylab_analysis.infusion_group import GroupParameters, analyze_recording, build_groups
from sippylab_analysis.infusion_dataset import _read_node, _write_node
from sippylab_analysis.infusion_group_plots import (figure_choices, make_figure,
    movement_detail_figure, movement_review_figure, save_group_results)
from sippylab_analysis.infusion_group_settings import GroupSettings
from sippylab_analysis.infusion_group_traces import lfp_preview
from sippylab_analysis.infusion_group_movement import (
    MOVEMENT_TYPES, MovementParameters, MovementGroupParameters, analyze_movement, build_movement_groups,
    detect_recording, rebaseline_movement_records, review_signature)


def synthetic_session():
    camera = np.arange(3600)/30
    n = len(camera)
    pupil = 10 + .01*np.sin(2*np.pi*.7*camera)
    pupil[600] += 2
    pupil[2400] -= 2
    pupil[1500] += 4
    whisker = np.zeros(n)
    whisker[[900, 2700]] = 5
    face = np.zeros(n)
    face[[1200, 3000]] = 5
    closed = np.zeros(n, bool)
    closed[1500] = True
    gap = np.zeros(n, bool)
    gap[2100] = True
    metrics = pd.DataFrame(dict(ws_time_s=camera, in_ws_coverage=np.ones(n, bool),
        pupil_px=pupil, eye_closed=closed, acquisition_gap_before=gap,
        whisker_z=whisker, face_z=face))
    fs = 1000
    wave_time = np.arange(120*fs)/fs
    ws = dict(sampling_rate_hz=fs, vm_mV=-70+np.sin(2*np.pi*2*wave_time),
              lfp_uV=np.sin(2*np.pi*3*wave_time))
    session = dict(wavesurfer=ws,
        analysis_data=dict(wavesurfer=ws, video_metrics=metrics),
        qc_exclusions=dict(intervals=[]),
        infusions=dict(measured_WS=dict(onset_s=np.array([60.]), offset_s=np.array([65.]))))
    return session


def source_row(mouse="M1", session_id="R1"):
    return dict(path="synthetic.h5", file_size=123, file_mtime_ns=456,
        raw_cell_id="4", session_id=session_id, mouse_id=mouse,
        recording_date="2026-09-24", treatment="Cocaine", dose_mg_kg="10",
        cell_type="D1", vm_region="DLS", lfp_region="RSC",
        acquisition_start="2026-09-24T10:00:00" if session_id == "R1" else "2026-09-24T11:00:00")


class InfusionMovementTests(unittest.TestCase):
    def test_detects_only_whisker_and_face_on_saved_clock(self):
        session = synthetic_session()
        detection = detect_recording(session, MovementParameters())
        self.assertEqual(set(detection["onsets"]), {"whisker", "face"})
        self.assertEqual(detection["onsets"]["whisker"].tolist(), [900, 2700])
        self.assertEqual(detection["onsets"]["face"].tolist(), [1200, 3000])
        # The detector must not bridge an excluded camera frame.
        session["analysis_data"]["video_metrics"].loc[899, "whisker_z"] = np.nan
        self.assertNotIn(900, detect_recording(session, MovementParameters())["onsets"]["whisker"])

    def test_reviews_rates_and_complete_event_epochs(self):
        session = synthetic_session()
        row = source_row()
        criteria = MovementParameters()
        signature = review_signature(row, criteria)
        approvals = {name: dict(status="approved", signature=signature) for name in MOVEMENT_TYPES}
        group = GroupParameters(pre_start_s=-50, post_end_s=50, lfp_filter_enabled=False)
        movement = analyze_movement(session, row, criteria, group,
                                    {"vm": session["wavesurfer"]["vm_mV"],
                                     "lfp": session["wavesurfer"]["lfp_uV"]}, approvals)
        whisker = movement["types"]["whisker"]["periods"]
        self.assertEqual(set(whisker), {"early", "late"})
        self.assertEqual((whisker["early"]["count"], whisker["late"]["count"]), (1, 1))
        self.assertAlmostEqual(whisker["early"]["rate_hz"], 1.0 / 55.0, places=4)
        self.assertEqual(whisker["early"]["traces"]["vm"]["events"].shape, (1, 3001))
        self.assertEqual(whisker["late"]["traces"]["lfp"]["count"], 1)
        self.assertTrue(all(e["period"] == "pre_infusion" for e in movement["events"]
                            if e["ws_time_s"] < 60))
        post_events = [e for e in movement["events"] if e["ws_time_s"] >= 65]
        self.assertEqual(post_events[0]["epoch_index"].get("vm"), 0)
        # Events outside the shared infusion window (-10..0 s / 0..10 s) are still included in Early/Late
        narrow_group = GroupParameters(pre_start_s=-10, pre_end_s=0, post_start_s=0, post_end_s=10, lfp_filter_enabled=False)
        full_movement = analyze_movement(session, row, criteria, narrow_group,
                                         {"vm": session["wavesurfer"]["vm_mV"],
                                          "lfp": session["wavesurfer"]["lfp_uV"]}, approvals)
        self.assertEqual(full_movement["types"]["whisker"]["periods"]["early"]["traces"]["vm"]["count"], 1)
        self.assertEqual(full_movement["types"]["whisker"]["periods"]["late"]["traces"]["vm"]["count"], 1)

    def test_early_and_late_separation_and_adjustable_baseline(self):
        # 245 s recording: infusion 60..65 s, post-infusion 65..245 s (3 min):
        # early = [65, 125) s (0-1 min after infusion), late = [185, 245) s (last 1 min, 2-3 min after infusion)
        n = 245 * 30
        camera = np.arange(n) / 30.0
        whisker = np.zeros(n)
        # Pre (30 s -> ignored), Early (90 s), Mid 1-2 min (150 s -> neither early nor late), Late (210 s)
        whisker[[900, 2700, 4500, 6300]] = 5.0
        face = np.zeros(n)
        metrics = pd.DataFrame(dict(
            ws_time_s=camera, in_ws_coverage=np.ones(n, bool),
            pupil_px=np.full(n, 10.0), eye_closed=np.zeros(n, bool),
            acquisition_gap_before=np.zeros(n, bool), whisker_z=whisker, face_z=face,
        ))
        fs = 1000
        wave_time = np.arange(245 * fs) / fs
        # Linear ramp on Vm and LFP so different baseline windows give distinct rebased traces
        vm = -70.0 + 0.5 * wave_time
        lfp = 2.0 * wave_time
        ws = dict(sampling_rate_hz=fs, vm_mV=vm, lfp_uV=lfp)
        session = dict(
            wavesurfer=ws, analysis_data=dict(wavesurfer=ws, video_metrics=metrics),
            qc_exclusions=dict(intervals=[]),
            infusions=dict(measured_WS=dict(onset_s=np.array([60.0]), offset_s=np.array([65.0]))),
        )
        row = source_row()
        criteria = MovementParameters(epoch_baseline_start_s=-0.5, epoch_baseline_end_s=0.0)
        criteria.validate()
        # Changing epoch_baseline_* must not alter movement QC review signature
        self.assertEqual(review_signature(row, criteria), review_signature(row, MovementParameters()))
        approvals = {name: dict(status="approved", signature=review_signature(row, criteria)) for name in MOVEMENT_TYPES}
        mv = analyze_movement(session, row, criteria, GroupParameters(lfp_filter_enabled=False),
                              {"vm": vm, "lfp": lfp}, approvals)
        periods = mv["types"]["whisker"]["periods"]
        self.assertEqual(set(periods), {"early", "late"})
        self.assertEqual(periods["early"]["count"], 1)
        self.assertEqual(periods["late"]["count"], 1)
        self.assertAlmostEqual(periods["early"]["rate_hz"], 1.0 / 60.0, places=4)
        self.assertAlmostEqual(periods["late"]["rate_hz"], 1.0 / 60.0, places=4)
        t_trace = mv["trace_time_s"]
        mask_05_00 = (t_trace >= -0.5 - 1e-9) & (t_trace <= 0.0 + 1e-9)
        self.assertAlmostEqual(float(np.mean(periods["early"]["traces"]["vm"]["mean"][mask_05_00])), 0.0, places=4)
        # Rebaseline in-memory to [-1.0, -0.5] and verify baseline mean shifts to 0 on [-1.0, -0.5]
        rec = dict(metadata=row, movement=mv)
        rebaseline_movement_records([rec], -1.0, -0.5)
        mask_10_05 = (t_trace >= -1.0 - 1e-9) & (t_trace <= -0.5 + 1e-9)
        self.assertAlmostEqual(float(np.mean(periods["early"]["traces"]["vm"]["mean"][mask_10_05])), 0.0, places=4)
        self.assertAlmostEqual(float(np.mean(periods["late"]["traces"]["lfp"]["mean"][mask_10_05])), 0.0, places=4)

    def test_revision_invalidates_approval_and_rates_use_mice(self):
        row, criteria = source_row(), MovementParameters()
        self.assertNotEqual(review_signature(row, criteria),
                            review_signature(dict(row, file_mtime_ns=457), criteria))
        self.assertNotEqual(review_signature(row, criteria),
                            review_signature(row, replace(criteria, threshold_z=4)))
        self.assertEqual(review_signature(row, criteria),
                         review_signature(row, replace(criteria, epoch_baseline_start_s=-0.3, epoch_baseline_end_s=0.0)))
        session = synthetic_session()
        approvals = {name: dict(status="approved", signature=review_signature(row, criteria)) for name in MOVEMENT_TYPES}
        movement = analyze_movement(session, row, criteria,
            GroupParameters(pre_start_s=-50, post_end_s=50, lfp_filter_enabled=False), {}, approvals)
        first = dict(metadata=row, movement=movement)
        second = deepcopy(first)
        second["metadata"] = source_row(session_id="R2")
        second_early = second["movement"]["types"]["whisker"]["periods"]["early"]
        second_early.update(count=2, valid_duration_s=15., rate_hz=2./15.)
        third = deepcopy(first)
        third["metadata"] = source_row(mouse="M2")
        duplicate_cell = deepcopy(first)
        duplicate_cell["metadata"] = dict(source_row(), raw_cell_id="5")
        groups = build_movement_groups([first, second, third, duplicate_cell], MovementGroupParameters(2))
        rate = next(g for g in groups if g["signal"] == "rate" and g["movement_type"] == "whisker")
        self.assertEqual(len(rate["units"]), 2)
        # Early spans post-infusion (55 s in synthetic_session): (1+2)/(55+15) = 3/70
        self.assertAlmostEqual(rate["units"][0]["early"], 3.0 / 70.0, places=3)
        self.assertTrue(np.isnan(rate["units"][1]["early"]))
        self.assertEqual(rate["included_event_counts"], [3, 2])
        self.assertEqual(rate["statistics"]["n"], 1)
        lone = next(g for g in build_movement_groups([first], MovementGroupParameters(2))
                    if g["signal"] == "rate" and g["movement_type"] == "whisker")
        self.assertEqual(lone["included_event_counts"], [0, 0])

    def test_trace_minimum_pools_events_within_cell_before_equal_unit_average(self):
        session, row, criteria = synthetic_session(), source_row(), MovementParameters()
        approvals = {name: dict(status="approved", signature=review_signature(row, criteria)) for name in MOVEMENT_TYPES}
        movement = analyze_movement(session, row, criteria,
            GroupParameters(pre_start_s=-50, post_end_s=50, lfp_filter_enabled=False),
            {"vm": session["wavesurfer"]["vm_mV"], "lfp": session["wavesurfer"]["lfp_uV"]}, approvals)
        first = dict(metadata=row, movement=movement)
        second = deepcopy(first)
        second["metadata"] = source_row(session_id="R2")
        second_event = second["movement"]["types"]["whisker"]["periods"]["early"]["traces"]["vm"]["events"]
        second_event += 2.
        duplicate_cell = deepcopy(first)
        duplicate_cell["metadata"] = dict(source_row(), raw_cell_id="5")
        groups = build_movement_groups([first, second, duplicate_cell], MovementGroupParameters(2))
        vm = next(g for g in groups if g["signal"] == "vm" and g["movement_type"] == "whisker")
        lfp = next(g for g in groups if g["signal"] == "lfp" and g["movement_type"] == "whisker")
        original = first["movement"]["types"]["whisker"]["periods"]["early"]["traces"]["vm"]["events"][0]
        np.testing.assert_allclose(vm["units"][0]["early"], original+1.)
        self.assertEqual(vm["included_event_counts"], [2, 2])
        self.assertEqual(len(lfp["units"]), 1)
        self.assertEqual(lfp["mouse_count"], 1)
        self.assertEqual(lfp["included_event_counts"], [0, 0])
        self.assertTrue(np.isnan(lfp["early_mean"]).all())
        stricter = next(g for g in build_movement_groups([first, second], MovementGroupParameters(3))
                        if g["signal"] == "vm" and g["movement_type"] == "whisker")
        self.assertEqual(stricter["included_event_counts"], [0, 0])
        self.assertFalse(stricter["units"][0]["eligible"][0])

    def test_group_analysis_figures_and_versioned_export(self):
        row, criteria = source_row(), MovementParameters()
        row.update(include_vm=True, include_lfp=True, include_movement=True, include_ramp=False)
        signature = review_signature(row, criteria)
        row["movement_reviews"] = {name: dict(status="approved", signature=signature) for name in MOVEMENT_TYPES}
        group_parameters = GroupParameters(pre_start_s=-50, post_end_s=50, lfp_filter_enabled=False)
        record = analyze_recording(synthetic_session(), row, group_parameters,
                                   movement_parameters=criteria)
        group_criteria = MovementGroupParameters(1)
        result = dict(parameters=asdict(group_parameters), movement_parameters=asdict(criteria),
                      movement_group_parameters=asdict(group_criteria),
                      selection=[row], records=[record], skipped=[],
                      groups=build_groups([record]), movement_groups=build_movement_groups([record], group_criteria))
        movement_choices = [choice for choice in figure_choices(result) if choice["tab"] == "movement_results"]
        self.assertTrue(any(choice["kind"] == "movement_rate" for choice in movement_choices))
        self.assertTrue(any(choice["kind"] == "movement_heatmap" for choice in movement_choices))
        self.assertTrue(any(choice["kind"] == "movement_individual_rate" for choice in movement_choices))
        for choice in movement_choices:
            fig = make_figure(result, choice)
            self.assertTrue(fig.axes)
            if choice["kind"] in {"movement_rate", "movement_trace", "movement_individual_rate",
                                  "movement_individual_trace"}:
                title = " ".join(fig.axes[0].get_title().split())
                self.assertIn("Early (0–1 min)=", title)
                self.assertIn("Late (last 1 min)=", title)
            fig.clear()
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            folder = save_group_results(result, temp, save_figures=False)
            with h5py.File(folder / "group_results.h5", "r") as handle:
                self.assertEqual(handle.attrs["schema_version"], "infusion_group_v14")
                self.assertIn("movement", handle["records"]["item_000000"])
            self.assertTrue((folder / "movement_events.csv").is_file())
            self.assertTrue((folder / "movement_groups.csv").is_file())
            rate_group = next(group for group in result["movement_groups"] if group["signal"] == "rate")
            minimal = dict(result, records=[], groups=[], movement_groups=[rate_group])
            figures_folder = save_group_results(minimal, temp, save_figures=True)
            self.assertTrue(list((figures_folder / "Movement").rglob("*.png")))

    def test_qc_settings_and_individual_panel_order(self):
        session = synthetic_session()
        row = source_row()
        criteria = MovementParameters()
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            settings = GroupSettings(QSettings(str(Path(temp) / "movement.ini"), QSettings.IniFormat))
            settings.save_movement(criteria)
            self.assertEqual(settings.load_movement()["threshold_z"], 3.)
            self.assertEqual(settings.load_movement_group().min_events_per_unit_period, 5)
            settings.save_movement_group(MovementGroupParameters(7))
            self.assertEqual(settings.load_movement_group().min_events_per_unit_period, 7)
            settings.save_movement_review(row, criteria, "whisker", "approved")
            self.assertEqual(settings.load_movement_reviews(row, criteria)["whisker"]["status"], "approved")
            self.assertEqual(settings.load_movement_reviews(row, replace(criteria, threshold_z=4)), {})
            self.assertEqual(settings.load_movement_reviews(dict(row, file_mtime_ns=457), criteria), {})
        detection = detect_recording(session, criteria)
        review_figure = movement_review_figure(detection, "whisker")
        self.assertEqual(len(review_figure.axes), 1)
        self.assertIn("Whisker", review_figure._suptitle.get_text())
        review_figure.clear()
        constriction = movement_review_figure(detection, "face")
        self.assertEqual(len(constriction.axes), 1)
        self.assertGreater(constriction.axes[0].lines[0].get_ydata()[1200], 0)
        constriction.clear()
        when = 20.
        visible = (detection["time_s"] >= when-1) & (detection["time_s"] <= when+2)
        detail = dict(time_s=detection["time_s"][visible]-when,
            signals={name: values[visible] for name, values in detection["signals"].items()},
            physiology=lfp_preview(session, row, GroupParameters(lfp_filter_enabled=False), bounds=(-41, -38)),
            event_time_s=when, first_infusion_s=60., bounds_s=(-1., 2.))
        figure = movement_detail_figure(detail, "synthetic event")
        self.assertEqual(len(figure.axes), 4)
        labels = [axis.get_ylabel() for axis in figure.axes]
        self.assertTrue(labels[0].startswith("Vm"))
        self.assertTrue(labels[1].startswith("LFP"))
        self.assertTrue(labels[2].startswith("Whisker"))
        figure.clear()
        lfp_only = deepcopy(detail)
        del lfp_only["physiology"]["signals"]["vm"]
        figure = movement_detail_figure(lfp_only, "LFP-only event")
        self.assertEqual(len(figure.axes), 3)
        self.assertTrue(figure.axes[0].get_ylabel().startswith("LFP"))
        figure.clear()

    def test_saved_hdf_camera_metrics_round_trip(self):
        source = synthetic_session()
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as temp:
            path = Path(temp) / "session.h5"
            with h5py.File(path, "w") as handle:
                _write_node(handle, "session", source)
            with h5py.File(path, "r") as handle:
                restored = _read_node(handle["session"])
        detected = detect_recording(restored, MovementParameters())
        self.assertEqual(detected["onsets"]["whisker"].tolist(), [900, 2700])


if __name__ == "__main__":
    unittest.main()

"""New infusion workflow: scientific contracts, native HDF5 data and Qt smoke."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import cv2
import h5py
import numpy as np
import pandas as pd
import pytest
from PyQt5.QtWidgets import QApplication

from sippylab_analysis.infusion_intrinsic import (membrane_resistance, ramp_rheobase,
    MSN_LEVELS_PA, first_ap, recording_ids, stimulus_window)
from sippylab_analysis.infusion_alignment import (align_clocks, ttl_edges, robust_affine,
    AlignmentParameters, build_aligned_session, qc_video_result)
from sippylab_analysis.infusion_dataset import (new_dataset, add_session, save_dataset,
    load_dataset, validate_dataset)
from sippylab_analysis.video_session import BODY_PARTS, RISE, FALL, load_session


def step(level=-200, resistance=100, fs=20000):
    vm = np.full(round(2*fs), -70.)
    current = np.full(len(vm), 12.5)  # holding current is not a step amplitude
    start, stop = round(.5*fs), round(fs)
    current[start:stop] += level
    vm[start:stop] += level*resistance/1000
    return dict(vm_mV=vm, current_pA=current, sampling_rate_hz=fs,
                injection_window_s=np.array([.5, 1.]))


@pytest.mark.parametrize("cell_type", ["MSN", "D1", "D2", "Undetermined MSN"])
def test_msn_equal_level_weight_not_sweep_weight(cell_type):
    sweeps = {"repeat1": step(-200, 100), "repeat2": step(-200, 300), "other": step(-25, 400)}
    result = membrane_resistance(sweeps, cell_type)
    assert result["mean_MOhm"] == pytest.approx(300)  # mean(mean(100,300), 400)
    assert result["valid_level_count"] == 2
    assert result["expected_level_count"] == 8
    assert result["accepted_sweep_count"] == 3
    np.testing.assert_array_equal(result["missing_levels_pA"], np.arange(-175, -25, 25))


def test_full_injection_window_and_rejection():
    sweep = step(-200, 100)
    sweep["vm_mV"][10000:18000] = -110.  # first 400 ms, not the last 100 ms
    result = membrane_resistance({"a": sweep}, "MSN")
    assert result["mean_MOhm"] == pytest.approx(180)
    rejected = membrane_resistance({"a": sweep}, "MSN", {"a": dict(accepted=False, reason="Artifact")})
    assert np.isnan(rejected["mean_MOhm"])
    assert rejected["valid_level_count"] == 0
    assert rejected["per_sweep_results"]["a"]["exclusion_reason"] == "Artifact"


def test_incomplete_nonfinite_and_non_msn_selected_step():
    bad = step()
    bad["vm_mV"][10001] = np.nan
    result = membrane_resistance({"bad": bad, "other": step(-25, 400), "chosen": step(-200, 100)}, "Other")
    assert result["mean_MOhm"] == pytest.approx(100)
    assert result["method"] == "legacy_selected_step"
    broken = step()
    broken["vm_mV"] = broken["vm_mV"][:15000]
    assert membrane_resistance({"a": broken}, "MSN")["valid_level_count"] == 0
    assert membrane_resistance({"cin": step(-200, 150)}, "CIN")["mean_MOhm"] == pytest.approx(150)
    assert membrane_resistance({"a": step(-200, 100)}, "Other", selected_current_pA=-100)["mean_MOhm"] == pytest.approx(100)


def ramp(fs=20000):
    sweep = step(fs=fs)
    times = np.arange(len(sweep["vm_mV"])) / fs
    sweep["vm_mV"] = -70 + 100*np.exp(-((times-.8)/.0008)**2) + 100*np.exp(-((times-.9)/.0008)**2)
    sweep["current_pA"] = 40 + np.clip((times-.5)*1000, 0, 500)
    return sweep


@pytest.mark.parametrize("fs", [10000, 20000, 40000])
def test_ramp_current_at_first_ap_threshold_without_holding_subtraction(fs):
    sweep = ramp(fs)
    result = first_ap(sweep)
    threshold = result["threshold_sample"]
    assert threshold < result["peak_sample"]
    assert .79 < threshold/fs < .8
    assert result["rheobase_pA"] == sweep["current_pA"][threshold]
    assert result["rheobase_pA"] > 330  # holding 40 pA retained
    assert result["threshold_vm_mV"] == sweep["vm_mV"][threshold]
    if fs == 20000:
        assert result["smoothing_samples"] == 11


def test_ramp_valid_count_threshold_edit_and_no_spikes():
    result = ramp_rheobase({"a": ramp(), "b": ramp(), "none": step()}, {"b": dict(accepted=False)})
    assert result["valid_count"] == 1 and result["expected_count"] == 3
    many = ramp_rheobase({str(i): ramp() for i in range(5)})
    assert many["valid_count"] == many["expected_count"] == 5
    assert not result["sweeps"]["none"]["accepted"]
    result = ramp_rheobase({"a": ramp()}, {"a": dict(dvdt_threshold_mV_ms=1000)})
    assert np.isnan(result["mean_pA"])
    assert result["sweeps"]["a"]["threshold_sample"] == -1


def test_metadata_window_ambiguity_and_raw_identity():
    assert recording_ids("MTH146_4_0039-0041.h5") == ("MTH146", "4", "MTH146_4_0039-0041")
    header = {"StimulusLibrary": {"Stimuli": {"one": {"Delegate": dict(TypeString=[b"Ramp"], Delay=[b"0.5"], Duration=[b"0.5"])}}}}
    assert stimulus_window(header, "Ramp") == (.5, 1.)
    header["StimulusLibrary"]["Stimuli"]["two"] = {"Delegate": dict(TypeString=[b"Ramp"], Delay=[b"1"], Duration=[b"1"])}
    assert stimulus_window(header, "Ramp") is None


@pytest.fixture
def acquisition(tmp_path):
    folder = tmp_path / "MTH146_Cocaine10_2026-09-14T15-03-20"
    folder.mkdir()
    video = folder / f"{folder.name}_cam0.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10., (80, 60))
    assert writer.isOpened()
    count = 250
    for i in range(count):
        writer.write(np.full((60, 80, 3), i % 255, np.uint8))
    writer.release()
    ns = np.arange(count, dtype=np.int64)*100_000_000 + 781898065231808
    ns[100:] += 200_000_000
    host = .25 + (ns-ns[0])/1e9
    host[50] += .035
    frames = pd.DataFrame(dict(frame_index=np.arange(count), host_elapsed_s=host, camera_timestamp_ns=ns))
    piezo_t = np.arange(.1, 27, .001)
    piezo = pd.DataFrame(dict(harp_elapsed_s=piezo_t, voltage_v=np.sin(piezo_t)))
    do3 = pd.DataFrame({RISE: [1., 10., 20.], FALL: [1.1, 10.1, 20.1]})
    do2 = pd.DataFrame({RISE: [10.5], FALL: [11.5]})
    for name, data in (("VideoTimestamps_cam0", frames), ("PiezoTrace", piezo), ("DO3Pulses", do3), ("DO2Pulses", do2)):
        data.to_csv(folder / f"{name}.csv", index=False)
    fs = 10000.
    ws = dict(sampling_rate_hz=fs, vm_mV=np.full(300000, -70.), lfp_uV=np.zeros(300000),
              do3_sync_V=np.zeros(300000), do2_syringe_V=np.zeros(300000), acquisition_timestamp=.68)
    for events, signal in ((do3, ws["do3_sync_V"]), (do2, ws["do2_syringe_V"])):
        for _, pulse in events.iterrows():
            first, end = np.rint((pulse[[RISE, FALL]].to_numpy() * 1.0001 + 1.75)*fs).astype(int)
            signal[first:end] = 5.
    columns = pd.MultiIndex.from_product([["model"], BODY_PARTS, ["x", "y", "likelihood"]], names=["scorer", "bodyparts", "coords"])
    tracking = pd.DataFrame(0., index=np.arange(count), columns=columns)
    for i, part in enumerate(BODY_PARTS):
        tracking[("model", part, "x")] = 15 + i*5 + np.sin(np.arange(count)/3 + i)
        tracking[("model", part, "y")] = 20 + i + np.cos(np.arange(count)/7)
        tracking[("model", part, "likelihood")] = .95
    return dict(video=video, frames=frames, piezo=piezo, do3=do3, do2=do2, ws=ws, tracking=tracking)


def align(acq, **kwargs):
    return align_clocks(acq["ws"], acq["frames"], acq["piezo"], acq["do3"], acq["do2"], **kwargs)


def test_camera_spacing_and_piezo_native_times(acquisition):
    a = align(acquisition)
    fit = a["clock_transforms"]["session_to_ws"]
    assert fit["slope"] == pytest.approx(1.0001, abs=1e-5)
    assert fit["offset_s"] == pytest.approx(1.75, abs=.0001)
    assert not a["DO2_validation"]["review_required"]
    video_delta = np.diff(a["video_ws_time_s"])
    assert video_delta[99]/np.median(video_delta) == pytest.approx(3)
    assert video_delta[49]/np.median(video_delta) == pytest.approx(1)  # PC jitter not retained
    assert len(a["piezo_ws_time_s"]) == len(acquisition["piezo"])
    assert "not independently calibrated" in a["limitation"]


def test_missing_extra_ambiguous_pulses_stop(acquisition):
    acquisition["do3"] = acquisition["do3"].iloc[:2]
    with pytest.raises(ValueError, match="equal counts"):
        align(acquisition)


def test_bad_width_and_do2_review(acquisition):
    acquisition["do3"].loc[1, FALL] += .04
    with pytest.raises(ValueError, match="DO3 alignment failed"):
        align(acquisition)
    acquisition["do3"].loc[1, FALL] -= .04
    acquisition["do2"][[RISE, FALL]] += .01
    a = align(acquisition)
    assert a["DO2_validation"]["review_required"]
    assert not a["DO2_validation"]["review_accepted"]


def test_ttl_boundary_robust_fit_outlier():
    with pytest.raises(ValueError, match="boundary"):
        ttl_edges(np.array([5., 0., 0.]), 1000)
    x = np.arange(20.)
    y = x*1.0001 + 3.
    y[10] += .1
    fit = robust_affine(x, y)
    assert fit["offset_s"] == pytest.approx(3, abs=.0001)
    assert fit["slope"] == pytest.approx(1.0001, abs=.00001)
    with pytest.raises(ValueError, match="positive"):
        AlignmentParameters(pair_tolerance_s=-1)


def aligned_session(acq):
    source = load_session(acq["video"])
    return build_aligned_session(source, acq["tracking"], acq["ws"], acq["do3"],
                                 dict(treatment="Cocaine", dose_mg_kg="10", source_pairing=dict(explicitly_confirmed=True)))


def dataset_for(session):
    dataset = new_dataset("MTH146")
    resistance = membrane_resistance({"a": step()}, "MSN")
    dataset["cells"]["4"] = dict(metadata=dict(raw_cell_id="4", cell_type="MSN", QC_decisions=dict(accepted=True)),
        characterization=dict(recordings={}), optopatch=dict(recordings={}),
        intrinsic_properties=dict(membrane_resistance=resistance, ramp_by_session={},
            characterization=dict(step_rheobase=dict(Rheobase_pA=100))), sessions={})
    session["alignment"]["QC_status"] = "accepted"
    result = ramp_rheobase({"a": ramp(), "b": ramp(), "c": ramp()})
    add_session(dataset, "4", "2026-09-14T15-03-20", session, result, result)
    return dataset


def test_baseline_ws_authority_and_saved_native_clocks(acquisition):
    session = aligned_session(acquisition)
    camera = session["video"]["cam0"]
    metrics = camera["metrics"]
    onset = session["infusions"]["measured_WS"]["onset_s"][0]
    mask = (metrics.ws_time_s < onset) & np.isfinite(metrics.pupil_px)
    expected = (metrics.pupil_px - metrics.loc[mask, "pupil_px"].mean()) / metrics.loc[mask, "pupil_px"].std(ddof=0)
    np.testing.assert_allclose(metrics.pupil_z, expected)
    native_host = camera["frames"].host_elapsed_s.copy()
    native_piezo = session["piezo"]["samples"].harp_elapsed_s.copy()
    display = qc_video_result(session)
    np.testing.assert_allclose(display.metrics.host_elapsed_s, metrics.ws_time_s)
    pd.testing.assert_series_equal(camera["frames"].host_elapsed_s, native_host)
    pd.testing.assert_series_equal(session["piezo"]["samples"].harp_elapsed_s, native_piezo)
    assert np.isnan(metrics.whisker_px.iloc[100])


def test_outside_ws_coverage_remains_native_but_not_analyzable(acquisition):
    for name in ("vm_mV", "lfp_uV", "do3_sync_V", "do2_syringe_V"):
        acquisition["ws"][name] = acquisition["ws"][name][:220000]
    session = aligned_session(acquisition)
    frames = session["video"]["cam0"]["metrics"]
    assert len(frames) == len(acquisition["frames"])
    outside = ~frames.in_ws_coverage
    assert outside.any()
    assert np.isnan(frames.loc[outside, "pupil_z"]).all()
    assert np.isnan(frames.loc[outside, "ws_sample_position"]).all()
    assert np.isfinite(frames.loc[outside, "pupil_px"]).any()


def test_hdf5_roundtrip_versioning_and_raw_cell(acquisition, tmp_path):
    session = aligned_session(acquisition)
    dataset = dataset_for(session)
    path = save_dataset(dataset, tmp_path / "results")
    assert path.parent.name == "run_001"
    again = save_dataset(dataset, tmp_path / "results")
    assert again.parent.name == "run_002"
    reopened = load_dataset(path)
    assert set(reopened["cells"]) == {"4"}
    saved = reopened["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    pd.testing.assert_frame_equal(saved["video"]["cam0"]["tracking"], acquisition["tracking"])
    pd.testing.assert_frame_equal(saved["video"]["cam0"]["frames"], session["video"]["cam0"]["frames"])
    pd.testing.assert_frame_equal(saved["piezo"]["samples"], session["piezo"]["samples"])
    with h5py.File(path, "r") as handle:
        group = handle["cells/4/sessions/2026-09-14T15-03-20"]
        assert group["video/cam0/frames/camera_timestamp_ns"].dtype == np.dtype("int64")
        assert group["piezo/samples/voltage_v"].compression == "gzip"
        assert group["wavesurfer/vm_mV"].dtype.kind == "f"
    assert (path.parent / "complete.json").exists()
    assert (path.parent / "intrinsic_summary.csv").exists()
    with pytest.raises(ValueError, match="already exists"):
        add_session(dataset, "4", "2026-09-14T15-03-20", session, {}, {})


def test_harp_replay_audit_and_native_samples_survive_alignment_and_hdf5(acquisition, tmp_path):
    original = aligned_session(acquisition)
    path = acquisition["video"].parent / "PiezoTrace.csv"
    data = pd.read_csv(path)
    pd.concat([data.iloc[:1000], data.iloc[684:1000], data.iloc[1000:]], ignore_index=True).to_csv(path, index=False)
    source_bytes = path.read_bytes()
    session = aligned_session(acquisition)
    samples = session["piezo"]["samples"]
    pd.testing.assert_frame_equal(samples.drop(columns="source_csv_line"), original["piezo"]["samples"])
    assert session["piezo"]["baseline_statistics"] == original["piezo"]["baseline_statistics"]
    audit = session["piezo"]["gap_QC"]
    assert audit["removed_duplicate_count"] == 316
    assert audit == session["video"]["cam0"]["gap_QC"]["piezo"]
    output = save_dataset(dataset_for(session), tmp_path / "replayed")
    saved = load_dataset(output)["cells"]["4"]["sessions"]["2026-09-14T15-03-20"]
    pd.testing.assert_frame_equal(saved["piezo"]["samples"], samples)
    assert saved["piezo"]["gap_QC"] == audit
    assert path.read_bytes() == source_bytes


def test_unaccepted_do2_cannot_publish(acquisition):
    dataset = dataset_for(aligned_session(acquisition))
    session = next(iter(dataset["cells"]["4"]["sessions"].values()))
    session["alignment"]["DO2_validation"]["review_required"] = True
    with pytest.raises(ValueError, match="explicit acceptance note"):
        validate_dataset(dataset)


def test_new_gui_and_seven_panel_qc(acquisition):
    from sippylab_analysis.infusion_gui import InfusionWindow, InfusionQC, IntrinsicQC
    app = QApplication.instance() or QApplication([])
    window = InfusionWindow()
    assert window.tabs.count() == 7
    assert not window.bridge.cleanup_button.isVisible()
    session = aligned_session(acquisition)
    qc = InfusionQC(session)
    qc.show()
    app.processEvents()
    assert set(qc.plots) == {"vm", "lfp", "pupil", "whisker", "face", "piezo"}
    qc.units.setCurrentIndex(1)
    qc.seek(120)
    assert "WaveSurfer" in qc.readout.text()
    for playhead in qc.playheads.values():
        assert playhead.value() == pytest.approx(qc.times[120])
    qc.plots["vm"].setXRange(4, 8, padding=0)
    for plot in qc.plots.values():
        np.testing.assert_allclose(plot.viewRange()[0], [4, 8])
    qc.close()
    intrinsic = IntrinsicQC({"a": step(-200), "b": step(-25, 400)}, "resistance")
    intrinsic.show()
    app.processEvents()
    assert intrinsic.calculation["mean_MOhm"] == pytest.approx(250)
    intrinsic.close()
    window.close()
    # Dispose the native widgets while this QApplication is still alive. The
    # exclusion editor has signal closures; leaving hidden windows to Python GC
    # can destroy their application during an unrelated later preview test.
    from PyQt5.QtCore import QCoreApplication, QEvent
    for widget in (qc, intrinsic, window):
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_closed_pending_qc_can_be_reopened_and_accepted(acquisition):
    from sippylab_analysis.infusion_gui import TrackingBridge
    app = QApplication.instance() or QApplication([])
    bridge = TrackingBridge()
    bridge.pair = dict(explicitly_confirmed=True)
    bridge.aligned_session = aligned_session(acquisition)
    bridge.result = qc_video_result(bridge.aligned_session)
    bridge.set_busy(False)
    delivered = []
    bridge.session_accepted.connect(delivered.append)
    bridge.show_qc()
    assert bridge.qc_windows[-1].accept_button.isEnabled()
    bridge.qc_windows[-1].accept_qc()
    assert delivered == [bridge.aligned_session]
    bridge.close_qc_windows()
    bridge.close()
    from PyQt5.QtCore import QCoreApplication, QEvent
    bridge.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_editable_ap_trough_search_window():
    from sippylab_analysis.infusion_intrinsic import characterization
    fs = 20000
    sweep = step(50, fs=fs)
    times = np.arange(len(sweep["vm_mV"])) / fs
    # One AP at 0.8 s, a shallow dip 10 ms later and a deeper dip 30 ms later.
    sweep["vm_mV"] = (-70 + 100*np.exp(-((times-.8)/.0008)**2)
                      - 10*np.exp(-((times-.81)/.002)**2) - 20*np.exp(-((times-.83)/.002)**2))
    short = characterization({"rec__a": sweep}, "MSN", ap_trough_window_ms=15.)
    long = characterization({"rec__a": sweep}, "MSN", ap_trough_window_ms=40.)
    assert short["parameters"]["ap_trough_window_ms"] == 15.
    assert long["parameters"]["ap_trough_window_ms"] == 40.
    short_row, long_row = short["F_I_curve"]["rec__a"], long["F_I_curve"]["rec__a"]
    assert short_row["spike_count"] == long_row["spike_count"] == 1
    assert short_row["trough_times_s"][0] == pytest.approx(.81, abs=.001)
    assert short_row["trough_vm_mV"][0] == pytest.approx(-80., abs=.5)
    assert long_row["trough_times_s"][0] == pytest.approx(.83, abs=.001)
    assert long_row["trough_vm_mV"][0] == pytest.approx(-90., abs=.5)
    with pytest.raises(ValueError, match="trough search window"):
        characterization({"rec__a": sweep}, "MSN", ap_trough_window_ms=0.)

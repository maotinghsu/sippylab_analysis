"""Saved data works without a DLC environment; only requested jobs are gated."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QSettings
from PyQt5.QtWidgets import QMessageBox

from sippylab_analysis import video_dlc, video_gui
from sippylab_analysis.video_dlc import DLCUnavailable, check_dlc_environment
from sippylab_analysis.video_gui import VideoWindow
from sippylab_analysis.video_session import load_session, analyze_session, atomic_json
from sippylab_analysis.infusion_gui import TrackingBridge
from test_video_session import app, recording, predictions
from test_infusion_batch import wait_until, window, accepted_cells
from test_infusion_workflow import acquisition, aligned_session, dataset_for


@pytest.fixture
def alerts(monkeypatch):
    result = []
    monkeypatch.setattr(video_gui.QMessageBox, "warning", lambda *args: result.append(args[-1]))
    return result


def dispose(widget):
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_missing_interpreter_does_not_start_process(tmp_path, monkeypatch):
    monkeypatch.setattr(video_dlc.subprocess, "Popen", lambda *a, **k: pytest.fail("No process for a missing executable"))
    with pytest.raises(DLCUnavailable, match="Existing analyzed data can still"):
        check_dlc_environment(tmp_path/"missing.exe", "track")


def test_existing_analysis_python_without_dlc_reports_missing_packages():
    # This test never imports DLC or starts tracking, even if it is installed.
    env_probe = subprocess.run([sys.executable, "-c", "import importlib.util;print(importlib.util.find_spec('deeplabcut') is None)"],
                               capture_output=True, text=True, check=True)
    if env_probe.stdout.strip() != "True":
        pytest.skip("Analysis interpreter happens to contain DLC")
    with pytest.raises(DLCUnavailable, match="Missing packages.*deeplabcut"):
        check_dlc_environment(sys.executable, "track")


class ProbeProcess:
    def __init__(self, *, missing=(), running=False):
        self.returncode = None if running else 0
        self.missing = missing
        self.killed = False

    def communicate(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("probe", timeout)
        return json.dumps(dict(missing=self.missing)).encode(), b""

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -1


def test_probe_checks_action_packages_without_importing_them(monkeypatch):
    calls = []
    def start(args, **kwargs):
        calls.append((args, kwargs))
        return ProbeProcess()
    monkeypatch.setattr(video_dlc.subprocess, "Popen", start)
    for action in ("track", "prepare", "labels", "retrain"):
        check_dlc_environment(sys.executable, action)
        args, kwargs = calls[-1]
        assert "find_spec" in args[2] and "import deeplabcut" not in args[2]
        assert ("napari" in json.loads(args[3])) == (action in {"prepare", "labels"})
        assert "Pupil_whisker_tracking" in kwargs["env"]["PYTHONPATH"]


@pytest.mark.parametrize("reason", ["cancel", "timeout"])
def test_probe_reaps_child_on_cancel_and_timeout(monkeypatch, reason):
    process = ProbeProcess(running=True)
    monkeypatch.setattr(video_dlc.subprocess, "Popen", lambda *a, **k: process)
    checks = iter([False, True])
    with pytest.raises(InterruptedError if reason == "cancel" else DLCUnavailable):
        check_dlc_environment(sys.executable, "track", cancel=lambda: next(checks) if reason == "cancel" else False,
                              timeout=0 if reason == "timeout" else 15)
    assert process.killed


def test_probe_start_failure_is_actionable(monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("Cannot launch interpreter")
    monkeypatch.setattr(video_dlc.subprocess, "Popen", broken)
    with pytest.raises(DLCUnavailable, match="Could not start"):
        check_dlc_environment(sys.executable, "track")


def test_startup_and_launcher_never_import_optional_tracking_packages(tmp_path):
    code = r'''
import importlib.abc, sys, os, runpy, faulthandler
faulthandler.dump_traceback_later(20)
from pathlib import Path
class BlockTracking(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'deeplabcut','napari','whisker_dlc','tensorflow','torch'}:
            raise AssertionError('Optional tracking package imported: '+fullname)
sys.meta_path.insert(0, BlockTracking())
os.environ['SIPPYLAB_DLC_PYTHON'] = str(Path(sys.argv[1])/'missing.exe')
os.environ['WHISKER_DLC_CONFIG'] = str(Path(sys.argv[1])/'missing.yaml')
from scipy.linalg import lstsq
import numpy as np
lstsq(np.eye(2),np.ones(2))
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QSettings
from PyQt5.QtGui import QFont, QFontDatabase
from sippylab_analysis.video_gui import VideoWindow
from sippylab_analysis.infusion_gui import InfusionWindow
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
app=QApplication([])
if not QFontDatabase().families():
    import matplotlib
    QFontDatabase.addApplicationFont(str(Path(matplotlib.get_data_path())/'fonts/ttf/DejaVuSans.ttf'))
    app.setFont(QFont('DejaVu Sans', 10))
windows=[VideoWindow(), InfusionWindow(), InfusionGroupWindow(QSettings(str(Path(sys.argv[1])/'settings.ini'), QSettings.IniFormat))]
for window in windows: window.close()
sys.argv=['run_gui.py','--check-launcher']
runpy.run_path('run_gui.py',run_name='__main__')
'''
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    # Match the batch launcher's DLL priority. Imports in this pytest process
    # can prepend other native-library directories to the inherited PATH.
    prefix = Path(sys.executable).parent
    env["PATH"] = os.pathsep.join(map(str, (prefix, prefix/"Library"/"bin", prefix/"Scripts"))) + os.pathsep + env["PATH"]
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        completed = subprocess.run([sys.executable, "-u", "-c", code, str(tmp_path)], env=env,
                                   capture_output=True, text=True, timeout=30)
    except subprocess.TimeoutExpired as error:
        pytest.fail(f"Startup timed out:\n{error.stdout}\n{error.stderr}")
    assert completed.returncode == 0, completed.stdout+completed.stderr
    assert "GUI launcher OK" in completed.stdout


@pytest.mark.parametrize("action", ["new_tracking", "refine_tracking", "open_napari", "offer_retraining", "start"])
def test_missing_dlc_preserves_open_preview_and_creates_no_job(app, recording, tmp_path, monkeypatch, alerts, action):
    gui = VideoWindow()
    gui.result = analyze_session(load_session(recording), predictions())
    gui.session = gui.result.session
    gui.can_refine = True
    gui.inference_config = "old_model.yaml"
    gui.dlc_python.setText(str(tmp_path/"missing.exe"))
    gui.retrack.setChecked(True)
    gui.show_qc()
    previous, viewer = gui.result, gui.qc_windows[0]
    monkeypatch.setattr(video_gui.QMessageBox, "question", lambda *args: QMessageBox.Yes)
    monkeypatch.setattr(gui, "launch_worker", lambda *args: pytest.fail("Must check dependencies before writing requests"))
    monkeypatch.setattr(video_gui, "SafeZonesDialog", lambda *args: pytest.fail("No ROI dialog before dependency check"))
    before = set(tmp_path.rglob("*"))
    try:
        getattr(gui, action)()
        assert len(alerts) == 1 and "DeepLabCut is unavailable" in alerts[0]
        assert gui.result is previous and gui.qc_windows == [viewer] and viewer.isVisible()
        assert gui.inference_config == "old_model.yaml" and gui.process is None and not gui.busy
        assert set(tmp_path.rglob("*")) == before
    finally:
        dispose(gui)


def test_probe_failure_and_retry_are_async_and_preserve_preview(app, recording, tmp_path, monkeypatch, alerts):
    gui = VideoWindow()
    gui.result = analyze_session(load_session(recording), predictions())
    gui.show_qc()
    viewer = gui.qc_windows[0]
    gui.dlc_python.setText(sys.executable)
    def unavailable(*args):
        raise DLCUnavailable("Missing DeepLabCut in selected Python")
    monkeypatch.setattr(video_gui, "check_dlc_environment", unavailable)
    continued = []
    try:
        gui.require_dlc("track", lambda: continued.append(True))
        wait_until(app, lambda: not gui.jobs)
        assert not continued and alerts == ["Missing DeepLabCut in selected Python"]
        assert gui.qc_windows == [viewer]
        monkeypatch.setattr(video_gui, "check_dlc_environment", lambda *args: None)
        gui.require_dlc("track", lambda: (continued.append(True), gui.set_busy(False)))
        wait_until(app, lambda: not gui.jobs)
        assert continued == [True] and gui.qc_windows == [viewer]
    finally:
        dispose(gui)


def test_cancel_probe_does_not_launch_action_or_show_error(app, monkeypatch, alerts):
    gui = VideoWindow()
    gui.dlc_python.setText(sys.executable)
    def slow(python, action, cancel):
        while not cancel():
            time.sleep(.01)
        raise InterruptedError("Cancelled DLC availability check")
    monkeypatch.setattr(video_gui, "check_dlc_environment", slow)
    try:
        gui.require_dlc("track", lambda: pytest.fail("Cancelled action must not continue"))
        gui.cancel()
        wait_until(app, lambda: not gui.jobs)
        assert not alerts and not gui.busy and not gui._dlc_probe_pending
    finally:
        dispose(gui)


def test_bridge_missing_tracking_reports_one_failure_without_cancellation(app, recording, tmp_path):
    bridge = TrackingBridge()
    failed, cancelled = [], []
    bridge.operation_failed.connect(failed.append)
    bridge.operation_cancelled.connect(lambda: cancelled.append(True))
    bridge.dlc_python.setText(str(tmp_path/"missing.exe"))
    bridge.output_dir = tmp_path/"empty"
    bridge.set_busy(True)
    try:
        bridge.session_ready(load_session(recording))
        assert len(failed) == 1 and not cancelled and not bridge.busy
    finally:
        dispose(bridge)


def test_infusion_refinement_rejection_keeps_queue_and_qc(window, acquisition, tmp_path, alerts):
    accepted_cells(window, ("4",))
    window.pairs = [dict(raw_cell_id="4", wavesurfer="MTH146_4_0042.h5")]
    session = aligned_session(acquisition)
    window.pending = dict(row=0, aligned_session=session)
    window.queue.configure("alignment", [0])
    window.queue.next()
    window.bridge.aligned_session = session
    window.bridge.pair = dict(explicitly_confirmed=True)
    from sippylab_analysis.infusion_gui import qc_video_result
    window.bridge.result = qc_video_result(session)
    window.bridge.can_refine = True
    window.bridge.dlc_python.setText(str(tmp_path/"missing.exe"))
    window.bridge.open_aligned_qc(session, allow_accept=True)
    viewer = window.bridge.qc_windows[0]
    window.bridge.refine_tracking()
    assert len(alerts) == 1 and not window.test_errors
    assert window.queue.running and window.queue.states[0] == "running"
    assert window.bridge.qc_windows == [viewer]


def test_saved_infusion_and_group_preview_without_dlc(window, app, acquisition, tmp_path, monkeypatch):
    from sippylab_analysis.infusion_dataset import save_dataset, load_dataset
    from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
    from sippylab_analysis.infusion_group import GroupParameters
    from sippylab_analysis.infusion_group_traces import load_ap_preview
    monkeypatch.setattr(video_gui, "check_dlc_environment", lambda *a: pytest.fail("Saved data must not probe DLC"))
    monkeypatch.setattr(video_gui.QInputDialog, "getItem", lambda *args: (args[3][0], True))
    window.bridge.dlc_python.setText(str(tmp_path/"absent.exe"))
    window.bridge.model_config.setText(str(tmp_path/"absent.yaml"))
    saved = save_dataset(dataset_for(aligned_session(acquisition)), tmp_path/"saved")
    original = saved.read_bytes()
    qc = window.inspect_saved(load_dataset(saved), saved)
    assert qc.isVisible() and qc.cap.isOpened() and {"vm", "lfp"} <= set(qc.plots)
    group = InfusionGroupWindow(QSettings(str(tmp_path/"settings.ini"), QSettings.IniFormat))
    try:
        group.load_paths([str(saved)])
        wait_until(app, lambda: group.worker is None)
        assert len(group.rows) == 1
        data = load_ap_preview(group.rows[0], GroupParameters())
        assert data is not None
        assert saved.read_bytes() == original
    finally:
        dispose(group)


@pytest.mark.parametrize("action", ["new_tracking", "refine_tracking"])
def test_valid_environment_dispatches_requested_worker_only_after_probe(app, recording, tmp_path, monkeypatch, alerts, action):
    gui = VideoWindow()
    gui.session = load_session(recording)
    gui.session.cache_dir = tmp_path/"cache"
    gui.output_dir = tmp_path/"output"
    gui.output_dir.mkdir()
    config = tmp_path/"config.yaml"
    config.write_text("project_path: example\n")
    gui.model_config.setText(str(config))
    gui.dlc_python.setText(sys.executable)
    gui.can_refine = True
    gui.current_tracking_path = gui.output_dir/"cleaned.h5"
    atomic_json(gui.output_dir/"complete.json", dict(project_config=str(config)))
    atomic_json(gui.output_dir/"safe_zones.json", dict(video_identity=gui.session.identity, bounds={}))
    calls = []
    monkeypatch.setattr(video_gui, "check_dlc_environment", lambda *a: calls.append("probe"))
    monkeypatch.setattr(gui, "launch_worker", lambda action, request: (calls.append(action), gui.set_busy(False)))
    try:
        getattr(gui, action)()
        assert gui.busy
        wait_until(app, lambda: not gui.jobs)
        assert calls == ["probe", "track" if action == "new_tracking" else "prepare"]
        assert not alerts
    finally:
        dispose(gui)


def test_failed_replacement_restores_previous_qc_and_cache_lock(app, recording, tmp_path, monkeypatch, alerts):
    from sippylab_analysis.video_storage import cache_lock
    gui = VideoWindow()
    previous = analyze_session(load_session(recording), predictions())
    previous.session.cache_dir = tmp_path/"cache"
    previous.session.cache_dir.mkdir()
    gui.result, gui.session = previous, previous.session
    gui.show_qc()
    gui.remember_analysis_context()
    gui.close_qc_windows()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    with cache_lock(previous.session.cache_dir):
        pass  # Replacement staging must be allowed to reacquire the cache lock.
    gui.session = object()
    gui.dlc_python.setText(str(tmp_path/"absent.exe"))
    try:
        gui.new_tracking()
        assert len(alerts) == 1 and gui.result is previous and gui.session is previous.session
        assert len(gui.qc_windows) == 1 and gui.qc_windows[0].isVisible()
        assert gui.qc_cache_context is not None and gui._analysis_context is None
    finally:
        dispose(gui)


def test_bridge_async_failure_and_retry_preserve_completed_work(window, app, recording, tmp_path, monkeypatch):
    accepted_cells(window, ("4",))
    completed = window.dataset["cells"]["4"]
    window.pairs = [dict(raw_cell_id="4", wavesurfer="MTH146_4_0042.h5")]
    window.queue.configure("alignment", [0])
    window.queue.next()
    bridge = window.bridge
    bridge.output_dir = tmp_path/"empty"
    bridge.dlc_python.setText(sys.executable)
    cancellations = []
    bridge.operation_cancelled.connect(lambda: cancellations.append(True))
    def unavailable(*args):
        raise DLCUnavailable("Missing deeplabcut")
    monkeypatch.setattr(video_gui, "check_dlc_environment", unavailable)
    bridge.set_busy(True)
    bridge.session_ready(load_session(recording))
    wait_until(app, lambda: not bridge.jobs)
    assert window.queue.states[0] == "failed" and len(window.test_errors) == 1 and not cancellations
    assert window.dataset["cells"]["4"] is completed
    assert window.queue.next(retry=True) == 0
    calls = []
    monkeypatch.setattr(video_gui, "check_dlc_environment", lambda *a: None)
    monkeypatch.setattr(bridge, "new_tracking_ready", lambda: (calls.append(True), bridge.set_busy(False)))
    bridge.set_busy(True)
    bridge.session_ready(load_session(recording))
    wait_until(app, lambda: not bridge.jobs)
    assert calls == [True] and not cancellations and len(window.test_errors) == 1
    assert window.dataset["cells"]["4"] is completed


def test_worker_spawn_failure_keeps_preview_available(app, recording, tmp_path, alerts):
    gui = VideoWindow()
    gui.result = analyze_session(load_session(recording), predictions())
    gui.show_qc()
    viewer, previous = gui.qc_windows[0], gui.result
    bad_python = tmp_path/"not_python.exe"
    bad_python.write_bytes(b"This is not an executable")
    gui.dlc_python.setText(str(bad_python))
    gui.worker_action = "track"
    gui.set_busy(True)
    try:
        gui.start_process(["-c", "pass"])
        wait_until(app, lambda: gui.process is None)
        assert len(alerts) == 1 and "Could not start" in alerts[0]
        assert not gui.busy and gui.result is previous and gui.qc_windows == [viewer]
    finally:
        dispose(gui)

"""Config-path compatibility for isolated DeepLabCut worker processes.

This module is stdlib-only so workers need not import the analysis/Qt package.
"""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import subprocess
import tempfile
import time


class DLCUnavailable(RuntimeError):
    """An optional tracking dependency is absent; saved analysis remains usable."""


def unavailable_message(detail):
    return ("DeepLabCut is unavailable. Existing analyzed data can still be opened and previewed.\n"
            "Select a valid DLC Python environment to run tracking, labeling, or training.\n\n" + detail)


def dlc_process_environment(action):
    """Use the same interpreter search paths for dependency checks and real jobs."""
    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    tracking_repo = Path(__file__).resolve().parents[2] / "Pupil_whisker_tracking"
    env["PYTHONPATH"] = str(tracking_repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    if action == "labels":
        env.pop("QT_QPA_PLATFORM", None)
    return env


def check_dlc_environment(python, action, cancel=lambda: False, timeout=15.):
    """Probe package availability without importing DLC/GPU libraries or writing files.

    Call from a background task. The short child is always reaped on cancellation
    or timeout. A successful probe does not claim that model inference has run.
    """
    python = Path(python)
    if not python.is_file():
        raise DLCUnavailable(unavailable_message(f"Python executable not found: {python}"))
    packages = ["deeplabcut", "numpy", "pandas", "yaml", "whisker_dlc"]
    if action in {"prepare", "labels"}:
        packages.append("napari")
    code = ("import importlib.util,json,sys; "
            "print(json.dumps({'missing':[p for p in json.loads(sys.argv[1]) "
            "if importlib.util.find_spec(p) is None]}))")
    if cancel():
        raise InterruptedError("Cancelled DLC availability check.")
    try:
        process = subprocess.Popen([str(python), "-c", code, json.dumps(packages)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
            env=dlc_process_environment(action), creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    except OSError as error:
        raise DLCUnavailable(unavailable_message(f"Could not start {python}: {error}")) from error
    deadline = time.monotonic()+timeout
    try:
        while True:
            if cancel():
                raise InterruptedError("Cancelled DLC availability check.")
            if time.monotonic() >= deadline:
                raise DLCUnavailable(unavailable_message(f"Checking {python} timed out after {timeout:g} seconds."))
            try:
                stdout, stderr = process.communicate(timeout=min(.1, max(.001, deadline-time.monotonic())))
                break
            except subprocess.TimeoutExpired:
                continue
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    if process.returncode:
        detail = stderr.decode("utf-8", "replace").strip()[-2000:]
        raise DLCUnavailable(unavailable_message(f"Interpreter check failed for {python}:\n{detail}"))
    try:
        missing = json.loads(stdout.decode("utf-8"))["missing"]
    except (ValueError, KeyError, UnicodeError) as error:
        raise DLCUnavailable(unavailable_message(f"Unexpected response from {python}. Select a Python interpreter.")) from error
    if missing:
        raise DLCUnavailable(unavailable_message(f"Missing packages in {python}: {', '.join(missing)}"))
    return dict(python=str(python), action=action, packages=packages)


@contextmanager
def dlc_config_path(saved_config, project_folder):
    """Give DLC a config located in the real project, preserving saved snapshots.

    DLC 3's read_config rewrites project_path to the config file's parent. Passing
    a snapshot in an output/cache folder would therefore redirect model lookup
    into that folder. Place a temporary copy directly in the real project instead;
    never replace its live config.yaml or modify the saved provenance snapshot.
    """
    saved_config = Path(saved_config).resolve()
    project_folder = Path(project_folder).resolve(strict=True)
    if not project_folder.is_dir():
        raise ValueError(f"DLC project folder is not a directory: {project_folder}")
    if saved_config.parent == project_folder:
        yield saved_config
        return

    config_bytes = saved_config.read_bytes()
    temporary_config = None
    try:
        # Close the handle before DLC opens it; required on Windows.
        with tempfile.NamedTemporaryFile(
                prefix=".sippylab_inference_", suffix=".yaml", dir=project_folder,
                mode="wb", delete=False) as stream:
            temporary_config = Path(stream.name)
            stream.write(config_bytes)
        yield temporary_config
    finally:
        if temporary_config is not None:
            temporary_config.unlink(missing_ok=True)

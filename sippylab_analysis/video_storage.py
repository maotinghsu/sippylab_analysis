"""Readable session folders and verified local copies for server recordings.

Only standard-library imports: the GUI and the isolated DLC worker both use this
module. Original recordings are read-only. Cache and output completion markers
are written after their files have been copied and verified.
"""
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import tempfile

DEFAULT_CACHE_ROOT = Path(r"C:\DLC\VideoCache")
VIDEO_EXTENSIONS = (".avi", ".mp4")
SIDECARS = ("VideoTimestamps_cam0.csv", "CameraPulses_cam0.csv", "DO2Pulses.csv", "DO3Pulses.csv",
            "PiezoTrace.csv", "recording_settings.json", "recording_summary.json")
COPY_CHUNK_BYTES = 4 * 1024 * 1024


def is_cam0_video(path):
    """Return True if path is a *_cam0.avi or *_cam0.mp4 video filename."""
    p = Path(path)
    return p.stem.lower().endswith("_cam0") and p.suffix.lower() in VIDEO_EXTENSIONS


def find_cam0_videos(folder):
    """Return sorted *_cam0.{avi,mp4} video paths inside folder."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and is_cam0_video(p))


def video_file_filter():
    """Qt file dialog filter accepting both AVI and MP4 cam0 recordings."""
    return "Video (*.avi *.mp4)"


def check_cancel(cancel):
    if cancel():
        raise InterruptedError("Cancelled; incomplete files will not be reused.")


def _io_path(path):
    """Use Windows extended paths for file I/O, without changing saved identities.

    DLC filenames plus the temporary .partial suffix can exceed MAX_PATH on
    lab shares. Explicit drive/UNC prefixes work even with LongPathsEnabled=0.
    Normalize relative paths and '..' before entering the extended namespace.
    """
    if os.name != "nt":
        return Path(path)
    path = os.path.abspath(path)
    if not path.startswith(("\\\\?\\", "\\\\.\\")):
        path = "\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path
    return Path(path)


def read_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path, value):
    """Replace one metadata file after its complete JSON is on disk."""
    path = Path(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def safe_component(value, label):
    """Accept human-readable Windows folder components, never paths."""
    value = str(value).strip()
    reserved = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{i}" for prefix in ("COM", "LPT") for i in range(1, 10)}
    if (not value or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
            or value.endswith((".", " ")) or value in (".", "..")
            or value.split(".")[0].upper() in reserved):
        raise ValueError(f"{label} must be a valid folder name, not a path.")
    return value


@dataclass(frozen=True)
class RecordingInfo:
    treatment: str
    dose_mg_kg: str
    recording_date: str
    mouse_id: str

    def __post_init__(self):
        object.__setattr__(self, "treatment", safe_component(self.treatment, "Treatment"))
        object.__setattr__(self, "mouse_id", safe_component(self.mouse_id, "Mouse ID"))
        try:
            dose = Decimal(str(self.dose_mg_kg))
        except InvalidOperation as exc:
            raise ValueError("Dosage must be a number in mg/kg.") from exc
        if not dose.is_finite() or dose < 0:
            raise ValueError("Dosage must be finite and nonnegative.")
        object.__setattr__(self, "dose_mg_kg", format(dose.normalize(), "f"))
        object.__setattr__(self, "recording_date", date.fromisoformat(self.recording_date).isoformat())

    @property
    def relative_folder(self):
        return Path(self.treatment) / f"{self.dose_mg_kg}mg_kg" / f"{self.recording_date}_{self.mouse_id}"


def parse_recording_info(folder_name):
    """Parse mouse/treatment-dose/timestamp folders into physical mg/kg metadata.

    Three- or four-digit integer dose codes encode hundredths of mg/kg:
    Cocaine075 is 0.75 and Cocaine1000 is 10. Other numeric formats retain
    their literal mg/kg value; undosed Saline is 0 mg/kg.
    """
    match = re.fullmatch(r"([^_]+)_(.+)_(\d{4}-\d{2}-\d{2})T\d{2}-\d{2}-\d{2}", folder_name)
    if not match:
        raise ValueError("Enter treatment, dose, recording date, and mouse ID for this folder.")
    mouse_id, treatment_dose, recording_date = match.groups()
    if treatment_dose.lower() == "saline":
        treatment, dose = "Saline", "0"
    else:
        treatment_match = re.fullmatch(r"([A-Za-z][A-Za-z _-]*?)(\d+(?:\.\d+)?)", treatment_dose)
        if not treatment_match:
            raise ValueError("The treatment/dosage could not be parsed. Enter them explicitly.")
        treatment, dose = treatment_match.groups()
        if re.fullmatch(r"\d{3,4}", dose):
            dose = str(Decimal(dose) / Decimal(100))
    return RecordingInfo(treatment, dose, recording_date, mouse_id)


def video_identity(video):
    """Original source identity; copying locally must not replace this identity."""
    video = Path(video).resolve()
    stat = video.stat()
    digest = hashlib.sha256()
    with video.open("rb") as stream:
        digest.update(stream.read(1024 * 1024))
        stream.seek(max(0, stat.st_size - 1024 * 1024))
        digest.update(stream.read(1024 * 1024))
    return dict(path=str(video), size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                edge_sha256=digest.hexdigest())


def reserve_session_folder(root, info, identity):
    """Reuse this source session or atomically reserve the next date_MouseID_N."""
    base = Path(root).resolve() / info.relative_folder
    base.parent.mkdir(parents=True, exist_ok=True)
    for number in range(1, 100000):
        candidate = base if number == 1 else base.with_name(f"{base.name}_{number}")
        try:
            candidate.mkdir()
        except FileExistsError:
            saved = read_json(candidate / "recording.json", {})
            if saved.get("video_identity") == identity and saved.get("recording") == asdict(info):
                return candidate
            continue
        atomic_json(candidate / "recording.json", dict(schema=2, recording=asdict(info), video_identity=identity))
        return candidate
    raise RuntimeError("Unable to allocate a recording folder.")


def reserve_run(parent, prefix="run"):
    """Atomically reserve a readable run_001 folder, including failed run numbers."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    for number in range(1, 100000):
        run = parent / f"{prefix}_{number:03d}"
        try:
            run.mkdir()
            return run
        except FileExistsError:
            continue
    raise RuntimeError("Unable to allocate a run folder.")


@contextmanager
def cache_lock(folder):
    """Cross-process lock released by the OS even if a worker crashes."""
    folder = Path(folder)
    lock_path = folder / ".active.lock"
    with lock_path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("This local session is in use by another operation.") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def file_digest(path, cancel=lambda: False):
    digest = hashlib.sha256()
    with _io_path(path).open("rb") as stream:
        while True:
            check_cancel(cancel)
            chunk = stream.read(COPY_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def copy_verified(source, destination, log=lambda message: None, cancel=lambda: False):
    """Copy without overwriting, check SHA-256, then publish the destination."""
    source, destination = _io_path(source), _io_path(destination)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    before = source.stat()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    digest = hashlib.sha256()
    copied = 0
    last_percent = -10
    created_temporary = False
    try:
        with source.open("rb") as reader, temporary.open("xb") as writer:
            created_temporary = True
            while True:
                check_cancel(cancel)
                chunk = reader.read(COPY_CHUNK_BYTES)
                if not chunk:
                    break
                writer.write(chunk)
                digest.update(chunk)
                copied += len(chunk)
                percent = int(copied * 100 / max(1, before.st_size))
                if percent >= last_percent + 10:
                    log(f"Copying {source.name}: {percent}%")
                    last_percent = percent
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"Source changed while copying: {source}")
        if copied != before.st_size or file_digest(temporary, cancel) != digest.hexdigest():
            raise ValueError(f"Copy verification failed: {source}")
        check_cancel(cancel)
        # The caller owns this new destination; publication never replaces a file.
        if destination.exists():
            raise FileExistsError(destination)
        temporary.rename(destination)
        shutil.copystat(source, destination)
        return dict(size=copied, sha256=digest.hexdigest())
    finally:
        if created_temporary:
            temporary.unlink(missing_ok=True)


def stage_recording(video, cache_root, info, log=lambda message: None, cancel=lambda: False):
    """Return (local video, cache session folder, original identity)."""
    video = Path(video).resolve()
    identity = video_identity(video)
    cache = reserve_session_folder(cache_root, info, identity)
    sources = [video] + [video.parent / name for name in SIDECARS if (video.parent / name).is_file()]
    signatures = {path.name: dict(size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns) for path in sources}
    with cache_lock(cache):
        saved = read_json(cache / "cache_complete.json", {})
        if saved.get("source_files") == signatures:
            local_folder = cache / saved["source_folder"]
            valid = all((local_folder / name).is_file() and
                        file_digest(local_folder / name, cancel) == details["sha256"]
                        for name, details in saved["files"].items())
            if valid:
                log(f"Reusing verified local copy: {local_folder / video.name}")
                return local_folder / video.name, cache, identity
        local_folder = reserve_run(cache / "source")
        if shutil.disk_usage(cache).free < sum(path.stat().st_size for path in sources):
            raise OSError(f"Not enough local disk space to copy this recording into {cache}.")
        copied = {}
        for source in sources:
            copied[source.name] = copy_verified(source, local_folder / source.name, log, cancel)
        check_cancel(cancel)
        if video_identity(video) != identity:
            raise ValueError("The source video changed while staging the recording.")
        atomic_json(cache / "cache_complete.json", dict(source_files=signatures, files=copied,
                    source_folder=str(local_folder.relative_to(cache)), video_identity=identity))
    return local_folder / video.name, cache, identity


def publish_tracking(local_run, output, log=lambda message: None, cancel=lambda: False):
    """Copy a completed local DLC run to durable output and verify every file."""
    local_run = Path(local_run)
    source_folder = _io_path(local_run)
    metadata = read_json(source_folder / "complete.json")
    if not metadata:
        raise ValueError("The local tracking run is incomplete.")
    for key in ("cleaned_file", "raw_file", "filtered_file"):
        if metadata.get(key) and not (source_folder / metadata[key]).is_file():
            raise ValueError(f"Completed tracking is missing {key}: {metadata[key]}")
    destination = reserve_run(Path(output) / "tracking")
    copied = {}
    # Path.is_file() silently returns False for ordinary Windows paths beyond
    # MAX_PATH. Enumerate in the extended namespace so sidecars are never skipped.
    for source in sorted(source_folder.iterdir()):
        if source.is_file() and source.name not in ("complete.json", "published.json"):
            copied[source.name] = copy_verified(source, destination / source.name, log, cancel)
    check_cancel(cancel)
    metadata = dict(metadata, files=copied, local_run=str(local_run))
    atomic_json(destination / "complete.json", metadata)
    atomic_json(local_run / "published.json", dict(destination=str(destination.resolve()), files=copied))
    return destination / metadata["cleaned_file"], metadata


def cleanup_cache(cache, cache_root, output):
    """Remove only this inactive managed cache, after checking durable results.

The GUI closes its QC windows first. Project videos live outside VideoCache and
    are never included here. Completed but unsaved tracking blocks cleanup;
    partial files from failed/cancelled workers can be explicitly discarded.
"""
    cache, root, output = Path(cache).resolve(), Path(cache_root).resolve(), Path(output).resolve()
    if root not in cache.parents or cache == root or not (cache / "recording.json").is_file():
        raise ValueError("Cleanup target is not a managed session beneath the configured cache root.")
    if cache == output or cache in output.parents:
        raise ValueError("Durable analysis output cannot be inside the local cache being removed.")
    latest = read_json(output / "latest_analysis.json", {})
    run = (output / latest.get("run", "")).resolve()
    if output not in run.parents or not (run / "complete.json").is_file():
        raise ValueError("Save a completed analysis before cleaning its local cache.")
    expected_identity = read_json(cache / "recording.json")["video_identity"]
    if read_json(run / "complete.json").get("video_identity") != expected_identity:
        raise ValueError("The saved analysis belongs to another recording.")
    required_results = ("frames.csv", "piezo.csv", "infusions.csv", "baseline.json",
                        "timing_qc.json", "parameters.json", "analysis_parameters.txt")
    for name in required_results:
        if not (run / name).is_file():
            raise ValueError(f"Saved analysis file is unavailable: {run / name}")
    with cache_lock(cache):
        for local_run in (cache / "tracking").glob("run_*"):
            if not (local_run / "complete.json").exists():
                continue
            published = read_json(local_run / "published.json", {})
            if not published:
                raise ValueError(f"Local tracking has not been safely saved: {local_run}")
            saved_folder = Path(published["destination"])
            if not (saved_folder / "complete.json").is_file():
                raise ValueError(f"Saved tracking is unavailable: {saved_folder}")
            for name, details in published["files"].items():
                if file_digest(saved_folder / name) != details["sha256"]:
                    raise ValueError(f"Saved tracking verification failed: {name}")
        # Never follow junctions/symlinks, including any unexpected entries.
        for directory, folders, files in os.walk(cache, followlinks=False):
            for name in folders + files:
                path = Path(directory) / name
                is_reparse_point = bool(getattr(path.lstat(), "st_file_attributes", 0) & 1024)
                if path.is_symlink() or is_reparse_point:
                    raise ValueError(f"Cleanup refuses linked paths: {path}")
        # Keep the session identity and OS lock; delete only our known payload folders.
        for name in ("source", "tracking", "requests", "refinement"):
            target = (cache / name).resolve()
            if target.parent != cache:
                raise ValueError("Cache cleanup target escaped the session directory.")
            if target.exists():
                shutil.rmtree(target)
        (cache / "cache_complete.json").unlink(missing_ok=True)

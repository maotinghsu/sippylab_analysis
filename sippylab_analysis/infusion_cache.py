"""Conservative cleanup of refinement-only video caches after HDF5 publication."""
import os
import shutil
from pathlib import Path

from .infusion_dataset import iter_sessions, load_dataset
from .infusion_signals import has_video
from .video_storage import cache_lock, file_digest, read_json, video_identity


def cleanup_verified_infusion_caches(h5_path, cache_root, log=lambda message: None):
    """Remove copied payloads only when source, tracking and HDF5 are durable.

    An inaccessible source or an unfinished refinement leaves the cache alone.
    The identity manifest and lock remain so the decision is auditable.
    """
    dataset = load_dataset(h5_path)
    root = Path(cache_root).resolve()
    results = []
    for cell_id, session_id, session in iter_sessions(dataset):
        if not has_video(session):
            continue
        camera = session["video"]["cam0"]
        stored = camera["source_paths"].get("cache_dir")
        if not stored:
            continue
        cache = Path(stored).resolve()
        if not cache.exists() or root not in cache.parents or cache == root:
            continue
        label = f"{cell_id or 'LFP'} / {session_id}"
        try:
            expected = camera["source_identity"]
            manifest = read_json(cache / "recording.json", {})
            if manifest.get("video_identity") != expected:
                raise ValueError("Cache identity differs from saved HDF5")
            original = Path(camera["source_paths"]["source_video"])
            actual = video_identity(original)
            if any(actual[key] != expected[key] for key in ("size", "edge_sha256")):
                raise ValueError("Original video is unavailable or changed")
            if (cache / "refinement").exists() and any((cache / "refinement").iterdir()):
                raise ValueError("Refinement work remains in the cache")
            if camera["tracking"].empty:
                raise ValueError("Saved HDF5 has no DLC tracking")
            with cache_lock(cache):
                for run in (cache / "tracking").glob("run_*"):
                    if not (run / "complete.json").exists():
                        raise ValueError(f"Incomplete tracking run: {run}")
                    published = read_json(run / "published.json", {})
                    destination = Path(published.get("destination", ""))
                    if not published or not (destination / "complete.json").is_file():
                        raise ValueError(f"Tracking run is not durably published: {run}")
                    for name, details in published["files"].items():
                        if file_digest(destination / name) != details["sha256"]:
                            raise ValueError(f"Durable tracking changed: {destination / name}")
                for directory, folders, files in os.walk(cache, followlinks=False):
                    for name in folders + files:
                        path = Path(directory) / name
                        if path.is_symlink() or bool(getattr(path.lstat(), "st_file_attributes", 0) & 1024):
                            raise ValueError(f"Linked cache path refused: {path}")
                for name in ("source", "tracking", "requests"):
                    target = (cache / name).resolve()
                    if target.parent != cache:
                        raise ValueError("Cache target escaped its managed session")
                    if target.exists():
                        shutil.rmtree(target)
                (cache / "cache_complete.json").unlink(missing_ok=True)
            results.append(dict(cell_id=cell_id, session_id=session_id, status="cleaned"))
            log(f"Cleaned verified infusion cache: {label}")
        except (OSError, ValueError, KeyError) as error:
            results.append(dict(cell_id=cell_id, session_id=session_id, status="retained", reason=str(error)))
            log(f"Retained infusion cache for {label}: {error}")
    return results

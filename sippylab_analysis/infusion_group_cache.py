"""Bounded, thread-safe in-memory session and stage cache for InfusionGroupWindow."""
from collections import OrderedDict
import threading


class SessionAnalysisCache:
    """Caches sliced HDF5 sessions and expensive per-recording intermediate stages."""

    def __init__(self, max_array_entries=256, max_meta_entries=512):
        self._lock = threading.RLock()
        self._max_array = int(max_array_entries)
        self._max_meta = int(max_meta_entries)
        self.sessions = OrderedDict()
        self.ap_vm = OrderedDict()
        self.lfp = OrderedDict()
        self.stft = OrderedDict()
        self.movement_detection = OrderedDict()
        self.fp_session = OrderedDict()
        self.stats = dict(hits=0, misses=0)

    def clear(self):
        with self._lock:
            for bucket in (
                self.sessions,
                self.ap_vm,
                self.lfp,
                self.stft,
                self.movement_detection,
                self.fp_session,
            ):
                bucket.clear()

    def get(self, bucket, key):
        with self._lock:
            if key in bucket:
                bucket.move_to_end(key)
                self.stats["hits"] += 1
                return bucket[key]
            self.stats["misses"] += 1
            return None

    def put(self, bucket, key, value, *, limit=None):
        max_len = self._max_array if limit is None else int(limit)
        with self._lock:
            bucket[key] = value
            bucket.move_to_end(key)
            while len(bucket) > max_len:
                bucket.popitem(last=False)
            return value

    def get_or_compute(self, bucket, key, fn, *, limit=None):
        cached = self.get(bucket, key)
        if cached is not None:
            return cached
        value = fn()
        return self.put(bucket, key, value, limit=limit)


def session_revision_key(row):
    return (
        str(row.get("path", "")),
        int(row.get("file_size", 0) or 0),
        int(row.get("file_mtime_ns", 0) or 0),
        "" if row.get("raw_cell_id") is None else str(row.get("raw_cell_id")),
        str(row.get("session_id", "")),
    )

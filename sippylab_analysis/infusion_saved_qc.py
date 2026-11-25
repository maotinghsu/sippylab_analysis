"""Isolated editor for a reopened mouse dataset; always publishes a new run."""
from copy import deepcopy
from pathlib import Path

from PyQt5.QtWidgets import QPushButton, QFileDialog, QMessageBox, QLabel

from .infusion_gui import InfusionQC
from .infusion_dataset import dataset_with_edited_session, save_dataset, get_session
from .infusion_signals import has_video
from .video_gui import Task
from .video_storage import cache_lock


class SavedInfusionQC(InfusionQC):
    def __init__(self, dataset, cell_id, session_id, source_path, video_path, parent=None):
        original = get_session(dataset, cell_id, session_id)
        # Raw arrays are read-only inputs. Only derived keys are replaced during
        # editing; do not deepcopy several gigabytes of native recording data.
        video = dict(original.get("video", {}))
        if has_video(original):
            cam0 = dict(original["video"]["cam0"])
            cam0["metrics"] = original["video"]["cam0"]["metrics"].copy()
            cam0["baseline_statistics"] = deepcopy(original["video"]["cam0"]["baseline_statistics"])
            if "pupil_settings" in original["video"]["cam0"]:
                cam0["pupil_settings"] = deepcopy(original["video"]["cam0"]["pupil_settings"])
            video["cam0"] = cam0
        session = dict(original, alignment=deepcopy(original["alignment"]), video=video)
        if "qc_exclusions" in original:
            session["qc_exclusions"] = deepcopy(original["qc_exclusions"])
        self.cache_context = None
        if has_video(original):
            cache = original["video"]["cam0"]["source_paths"].get("cache_dir", "")
            if cache and video_path and Path(cache).is_dir() and Path(cache) in Path(video_path).parents:
                self.cache_context = cache_lock(cache)
                self.cache_context.__enter__()
        try:
            super().__init__(session, parent, video_path, allow_accept=False)
        except Exception:
            self.release_cache()
            raise
        self.saved_dataset = dataset
        self.cell_id, self.session_id = cell_id, session_id
        self.source_path = Path(source_path) if source_path else None
        self.save_job = None
        owner = f"cell {cell_id}" if cell_id is not None else "LFP only — no patch"
        self.setWindowTitle(f"Saved infusion QC — {owner} / {session_id} — original preserved")
        self.save_revision_button = QPushButton("Review exclusions and save a NEW version…")
        self.save_revision_button.setEnabled(False)
        self.save_revision_button.clicked.connect(lambda: self.save_revision())
        self.layout().addWidget(self.save_revision_button)
        self.save_message = QLabel(f"Opened: {self.source_path or '(in-memory dataset)'}")
        self.save_message.setWordWrap(True)
        self.layout().addWidget(self.save_message)
        self.trim_editor.applied.connect(lambda: self.save_revision_button.setEnabled(True))
        self.pupil_settings_changed.connect(lambda *_: self.save_revision_button.setEnabled(True))

    def release_cache(self):
        if self.cache_context is not None:
            self.cache_context.__exit__(None, None, None)
            self.cache_context = None

    def closeEvent(self, event):
        super().closeEvent(event)
        if event.isAccepted():
            self.release_cache()

    def default_output_root(self):
        if self.source_path is None:
            return ""
        # Expected source: ROOT/Infusion_Intermediate/MOUSE/run_NNN/file.h5.
        for ancestor in self.source_path.parents:
            if ancestor.name == "Infusion_Intermediate":
                return str(ancestor.parent)
        return str(self.source_path.parent)

    def save_revision(self, output_root=None):
        if self.saving_revision or not self.has_unsaved_exclusions():
            return
        if not self.review_exclusions():
            return
        if output_root is None:
            output_root = QFileDialog.getExistingDirectory(self, "Output root for NEW numbered run", self.default_output_root())
        if not output_root:
            return
        edited = dataset_with_edited_session(self.saved_dataset, self.cell_id, self.session_id,
                                             self.aligned_session, self.source_path or "")
        self.saving_revision = True
        self.trim_editor.setEnabled(False)
        self.save_revision_button.setEnabled(False)
        self.save_message.setText("Saving whole mouse to a new run; original HDF5 remains unchanged…")
        job = Task(lambda log, cancel: save_dataset(edited, output_root, cancel), self)
        self.save_job = job
        outcome = {}
        job.result.connect(lambda path: outcome.update(path=path))
        job.error.connect(lambda error: outcome.update(error=error))

        def finished():
            self.saving_revision = False
            self.save_job = None
            self.trim_editor.setEnabled(True)
            job.deleteLater()
            if "error" in outcome:
                self.save_revision_button.setEnabled(True)
                self.save_message.setText("Save failed. Edits remain available; original HDF5 unchanged.")
                QMessageBox.warning(self, "Could not save exclusion revision", outcome["error"])
                return
            self.saved_dataset = edited
            self.source_path = outcome["path"]
            self.trim_editor.changed_since_save = False
            self.pupil_settings_modified = False
            self.save_message.setText(f"Saved NEW version: {self.source_path}\nAll other cells/sessions retained. No DLC or alignment rerun.")

        job.finished.connect(finished)
        job.start()

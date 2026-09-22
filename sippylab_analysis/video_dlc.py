"""Config-path compatibility for isolated DeepLabCut worker processes.

This module is stdlib-only so workers need not import the analysis/Qt package.
"""
from contextlib import contextmanager
from pathlib import Path
import tempfile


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

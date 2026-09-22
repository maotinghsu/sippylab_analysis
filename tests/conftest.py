"""Match the Windows GUI's SciPy-before-OpenCV native runtime initialization."""
import sys
import pytest

if sys.platform == "win32":
    import numpy as np
    from scipy.linalg import lstsq
    lstsq(np.eye(2), np.ones(2))


@pytest.fixture(autouse=True)
def isolated_infusion_settings(request, tmp_path, monkeypatch):
    """GUI tests must never read or replace the experimenter's last setup."""
    if "infusion" in request.node.fspath.basename:
        from PyQt5.QtCore import QSettings
        from sippylab_analysis import infusion_group_settings
        monkeypatch.setattr(infusion_group_settings, "QSettings",
            lambda *args: QSettings(str(tmp_path / "group_settings.ini"), QSettings.IniFormat))

# -*- coding: utf-8 -*-
"""
Vendored copy of pywavesurfer (BSD-3-Clause, Janelia/WaveSurfer project),
used to read WaveSurfer .h5 acquisition files.

Upstream / alternative install:  pip install pywavesurfer
Only loadDataFile is part of the public API.
"""
from .ws import loadDataFile

__all__ = ["loadDataFile", "ws"]

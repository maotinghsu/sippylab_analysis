# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""sippylab_analysis - deduplicated lab pipeline assembled from the original scripts."""
__version__ = "1.0.0"

from . import config

# Safe (pure-python) re-exports
from .io_utils import (decode_data, normalize_bonsai_dataframe, extract_h5_node,
                       load_h5_to_dict, h5_dict_pd, h5_dict_to_dataframe, merge_h5_files,
                       make_windows_safe_path, camera_sort_priority)
from .ephys_processing import (remove_aps_and_interpolate, remove_aps_and_interpolate_legacy,
                               find_ap_peaks, datasortedbytime, datasortedbytime_v2,
                               combine_and_average, wsdata_reader, process_and_append_sweeps,
                               ws_channel_factors,
                               Rheobase_AP_viewer, Intrinsic_property_analyzer,
                               F_I_Curved, AP_analyzer)
from .behavior_alignment import (Datanormalizer, normalize_epoch_data, process_behavior_and_ephys,
                                 extract_trial_epochs, extract_whitenoise_epochs,
                                 extract_passive_epochs, extract_chord_epochs,
                                 align_to_first_response_lick, align_gostate_behavior)
from .dlc_kinematics import (compute_whisker_kinematics, compute_bodypart_kinematics,
                             compute_pupil_diameter,
                             detect_movement_onsets, filter_spontaneous_movements,
                             filter_events_near_licks, filter_onsets_clean_baseline,
                             CameraWSAlignment, estimate_cam_ws_alignment,
                             estimate_cam_ws_offset, ws_indices_to_cam_frames,
                             PUPIL_PARTS, PUPIL_CLOSE_P, PUPIL_MIN_OPEN_POINTS,
                             PUPIL_CLOSE_MIN_FRAMES)
from .pupil_face_analysis import (pupil_tone_aligned_epochs,
                                  spontaneous_pupil_events,
                                  spontaneous_movement_events,
                                  analyze_dlc_sweep,
                                  signal_epochs_by_outcome,
                                  first_lick_times_by_outcome,
                                  vm_around_onsets,
                                  directional_pupil_onsets)
try:
    from .pupil_face_qc import (qc_preview_dlc_sweep, DLCQCRunner,
                                qc_preview_spontaneous_licks, LickQCRunner,
                                pick_cam0_video, onset_frames_from_result)
except Exception as _e:   # PyQt5/pyqtgraph might not be importable
    qc_preview_dlc_sweep = None
    DLCQCRunner = None
    qc_preview_spontaneous_licks = None
    LickQCRunner = None
    onset_frames_from_result = None
    pick_cam0_video = None
from .lfp_spectral import (bandpass_filter_lfp, calculate_welch_psd, calculate_raw_fft,
                           compute_paper_bandpower, compute_band_power)
from .plotting import classify_expertise, get_mean_sem_n, safe_sem, dataplotting
from .bonsai_convert import convert_bonsai_session

# Optional GUI modules (need PyQt5/pyqtgraph at runtime)
try:
    from . import interactive_preview
except Exception as _e:
    interactive_preview = None

# WaveSurfer reader (vendored pywavesurfer; needs h5py at runtime)
try:
    from .pywavesurfer.ws import loadDataFile
    from .pywavesurfer import ws as pywavesurfer_ws
except Exception as _e:
    loadDataFile = None
    pywavesurfer_ws = None

# Behavior-format compatibility (old vs new Bonsai/camera naming)
from .bonsai_compat import (find_behavior_videos, read_sounds, read_cam_timestamps,
                            camera_sort_priority as camera_sort_priority_both, detect_format)
from .analysis_helpers import *
from .analysis_plotting import *
from .timebase import (WaveSurferTrim, CameraTrim, resolve_ws_trim,
                       resolve_camera_trim, event_rows_in_trim,
                       complete_event_indices)

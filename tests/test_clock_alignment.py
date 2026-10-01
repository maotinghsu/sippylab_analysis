import numpy as np
import pandas as pd
import pytest

from sippylab_analysis.dlc_kinematics import (
    estimate_cam_ws_alignment,
    estimate_cam_ws_offset,
    filter_spontaneous_movements,
)
from sippylab_analysis.timebase import (
    complete_event_indices,
    event_rows_in_trim,
    resolve_camera_trim,
    resolve_ws_trim,
)


def test_estimate_cam_ws_offset_uses_median_residual():
    events = pd.DataFrame({
        'Wavesurfer': [np.nan, 81_010, 101_015, 121_005],
        'cam0_index': [0, 100, 300, 500],
    })

    assert estimate_cam_ws_offset(events, cam_fs=200, ws_fs=20_000) == 71_010


@pytest.mark.parametrize(
    'events',
    [
        pd.DataFrame({'Wavesurfer': [10_000]}),
        pd.DataFrame({'Wavesurfer': [10_000], 'cam0_index': [0]}),
    ],
)
def test_estimate_cam_ws_offset_rejects_missing_alignment(events):
    with pytest.raises(ValueError, match='alignment'):
        estimate_cam_ws_offset(events)


def test_offset_is_used_for_sound_exclusion_and_returned_ws_index():
    # Camera frame 100 maps to WS 81,000 only after adding this sweep's offset.
    # It therefore overlaps the sound and must be rejected. The old zero-origin
    # mapping incorrectly placed it at WS 10,000 and classified it spontaneous.
    assert filter_spontaneous_movements(
        [100], [81_000], cam_fs=200, ws_fs=20_000, offset=71_000) == []
    assert filter_spontaneous_movements(
        [100], [], cam_fs=200, ws_fs=20_000, offset=71_000) == [81_000]


def test_affine_alignment_recovers_mth066_effective_camera_rate():
    cam = np.arange(1000, 45_001, 1000, dtype=float)
    ws = 199.9920639 * cam + 69_348.1745
    # Integer frame assignment creates sub-frame residuals; one gross metadata
    # row must not move the fitted clock.
    ws = ws + np.resize(np.array([-45.0, 20.0, 55.0, -10.0]), len(ws))
    ws[7] += 10_000
    events = pd.DataFrame({'Wavesurfer': ws, 'cam0_index': cam})

    fit = estimate_cam_ws_alignment(events, ws_fs=20_000)

    assert fit.cam_fs == pytest.approx(100.004, abs=0.01)
    assert fit.slope_ws_per_frame == pytest.approx(199.992, abs=0.03)
    assert fit.offset_ws == pytest.approx(69_348, abs=80)
    assert fit.n_inliers == len(events) - 1
    # The MTH066 screenshot event falls inside a +2 s tone window after mapping.
    event_ws = float(fit.cam_to_ws(13_057))
    tone_ws = float(fit.cam_to_ws(12_949))
    assert 0 < (event_ws - tone_ws) / 20_000 < 2.0


def test_trim_helpers_keep_all_clocks_on_the_same_retained_interval():
    events = pd.DataFrame({
        'Wavesurfer': [15_000, 25_000, 35_000, 45_000],
        'cam0_index': [50, 100, 150, 200],
        'state_id': ['before', 'keep1', 'keep2', 'after'],
    })
    fit = estimate_cam_ws_alignment(events, ws_fs=20_000)
    trim = resolve_ws_trim([1.0, 2.0], n_samples=60_000, ws_fs=20_000)
    camera_trim = resolve_camera_trim(trim, fit, n_frames=300)
    kept = event_rows_in_trim(
        events, trim, local_ws=True, cam_start=camera_trim.start_frame)

    assert (trim.start_sample, trim.stop_sample) == (20_000, 40_000)
    assert kept['state_id'].tolist() == ['keep1', 'keep2']
    assert kept['Wavesurfer'].tolist() == [5_000, 15_000]
    assert kept['cam0_index'].tolist() == [25, 75]
    assert complete_event_indices(
        [20_500, 25_000, 39_000], trim, pre_sec=0.2, post_sec=0.3
    ) == [25_000]

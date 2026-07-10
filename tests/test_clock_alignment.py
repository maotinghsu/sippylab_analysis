import numpy as np
import pandas as pd
import pytest

from sippylab_analysis.dlc_kinematics import (
    estimate_cam_ws_offset,
    filter_spontaneous_movements,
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

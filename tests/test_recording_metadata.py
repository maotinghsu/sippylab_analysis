import json

import numpy as np
import pandas as pd
import pytest

from sippylab_analysis.analysis_helpers import (
    BRAIN_REGION_PAIR_SCHEMA,
    CELL_TONE_ASSIGNMENT_COLUMNS,
    update_retained_lfp_region,
    annotate_master_with_recording_regions,
    available_recording_types,
    build_cell_tone_assignment_table,
    canonical_brain_region,
    continuous_trace_or_none,
    compute_lfp_metrics,
    filter_master_by_recording,
    make_brain_region_pair,
    normalize_lfp_trials,
    parse_brain_region_pair,
    parse_cell_id_spec,
    recording_catalog_from_info,
    recording_catalog_from_master,
    recording_catalog_to_json,
    recording_region_map_from_master,
)


def test_continuous_trace_validator_rejects_missing_hdf_scalars():
    assert continuous_trace_or_none(np.nan) is None
    assert continuous_trace_or_none(3.5) is None
    assert continuous_trace_or_none([np.nan, np.nan]) is None
    assert continuous_trace_or_none([1.0], min_samples=2) is None
    np.testing.assert_array_equal(
        continuous_trace_or_none([1.0, np.nan, 2.0]),
        np.array([1.0, np.nan, 2.0]))


def test_per_cell_tone_assignment_table_has_requested_metadata():
    pooled = pd.DataFrame({
        'Mouse_ID': ['M2', 'M1', 'M1'],
        'Cell_type': ['D2', 'D1', 'D1'],
        'Brain_Region': ['pDS', 'DMS', 'DMS'],
        'Cell_counter': [2, 1, 1],
        'Behavior_Category': ['Naive', 'Expert', 'Expert'],
        'Go_Frequency': ['11 kHz', '5.6 kHz', '5.6 kHz'],
        'NoGo_Frequency': ['5.6 kHz', '11 kHz', '11 kHz'],
        'Hit_trial': [8, 11, 11],
        'Miss_trial': [3, 2, 2],
        'Timeout_trial': [4, 5, 5],
        'CorrectRejection_trial': [9, 12, 12],
    })

    result = build_cell_tone_assignment_table(pooled)

    assert result.columns.tolist() == CELL_TONE_ASSIGNMENT_COLUMNS
    assert result[['Mouse_ID', 'Cell_counter']].values.tolist() == [
        ['M1', 1], ['M2', 2]]
    assert result.loc[0, 'Behavioral_Group'] == 'Expert'
    assert result.loc[0, 'Go_Frequency'] == '5.6 kHz'
    assert result.loc[0, 'NoGo_Frequency'] == '11 kHz'
    assert result.loc[0, [
        'Hit_Trials', 'Miss_Trials', 'False_Alarm_Trials',
        'Correct_Rejection_Trials',
    ]].tolist() == [11, 2, 5, 12]


def test_region_aliases_and_cell_range_parser():
    assert canonical_brain_region(' RSP ') == 'RSC'
    assert canonical_brain_region('rsc') == 'RSC'
    assert canonical_brain_region('DMS') == 'DMS'
    assert parse_cell_id_spec('1-3, 5') == (1, 2, 3, 5)
    assert parse_cell_id_spec('1–3; 5') == (1, 2, 3, 5)
    assert parse_cell_id_spec(np.nan) is None
    with pytest.raises(ValueError, match='descending'):
        parse_cell_id_spec('5-3')
    with pytest.raises(ValueError, match='invalid Cells token'):
        parse_cell_id_spec('1-three')


def test_information_catalog_json_roundtrip_and_rsp_rsc_merge():
    info = pd.DataFrame({
        'Brain Region': ['DMS', 'RSP', 'RSC'],
        'Notes': ['Whole cell', 'LFP', 'LFP'],
        'Cells': ['1-3, 5', np.nan, '7'],
    })
    raw = recording_catalog_to_json(info, mouse_id='M1')
    assert json.loads(raw)[1]['Brain_Region'] == 'RSC'

    master = pd.DataFrame({
        'Mouse_ID': ['M1'] * 4,
        'Cell_counter': [1, 2, 5, 7],
        'Brain_Region': [['DMS', 'RSP']] * 4,
        'Recording_Info_JSON': [raw] * 4,
        'Sweep_type': ['GoNoGo'] * 4,
    })
    catalog = recording_catalog_from_master(master)
    assert set(catalog['Brain_Region']) == {'DMS', 'RSC'}
    assert available_recording_types(catalog, 'RSP') == ['LFP']

    whole, report = filter_master_by_recording(
        master, catalog, 'DMS', 'Whole cell')
    assert whole['Cell_counter'].tolist() == [1, 2, 5]
    assert report.iloc[0]['Cells'] == [1, 2, 3, 5]

    lfp, _ = filter_master_by_recording(master, catalog, 'RSC', 'LFP')
    # One matching RSC row has blank Cells, so the selection includes all cells.
    assert lfp['Cell_counter'].tolist() == [1, 2, 5, 7]


def test_blank_cells_means_all_for_selected_recording():
    info = pd.DataFrame({
        'Brain Region': ['RSP'], 'Notes': ['LFP'], 'Cells': [np.nan]})
    raw = recording_catalog_to_json(info, mouse_id='M2')
    master = pd.DataFrame({
        'Mouse_ID': ['M2'] * 3, 'Cell_counter': [1, 2, 9],
        'Brain_Region': [['RSP']] * 3,
        'Recording_Info_JSON': [raw] * 3,
    })
    catalog = recording_catalog_from_master(master)
    selected, _ = filter_master_by_recording(master, catalog, 'RSC', 'LFP')
    assert selected['Cell_counter'].tolist() == [1, 2, 9]


def test_legacy_catalog_requires_manual_type_and_uses_all_cells():
    master = pd.DataFrame({
        'Mouse_ID': ['OLD'] * 2,
        'Cell_counter': [1, 4],
        'Brain_Region': [['DMS', 'RSP'], ['DMS', 'RSP']],
    })
    catalog = recording_catalog_from_master(master)
    assert set(catalog['Brain_Region']) == {'DMS', 'RSC'}
    assert catalog['Recording_Type'].isna().all()
    assert available_recording_types(catalog, 'RSC') == ['Whole cell', 'LFP']
    selected, _ = filter_master_by_recording(master, catalog, 'RSC', 'LFP')
    assert selected['Cell_counter'].tolist() == [1, 4]


def test_versioned_region_pair_is_fixed_order_and_canonical():
    pair = make_brain_region_pair('DMS', 'RSP')
    assert pair == ['DMS', 'RSC']
    assert parse_brain_region_pair(pair) == ('DMS', 'RSC')
    assert parse_brain_region_pair("['DMS', 'RSP']") == ('DMS', 'RSC')
    assert parse_brain_region_pair(['DMS', '']) == ('DMS', None)
    with pytest.raises(ValueError, match='exactly two'):
        parse_brain_region_pair(['DMS'])
    with pytest.raises(ValueError, match='Whole-cell'):
        make_brain_region_pair('', 'RSC')


def test_editing_lfp_region_updates_only_prior_retained_rows_for_cell():
    dataset = {
        'Cell_counter': [1, 1, 1, 2],
        'Brain_Region': [
            ['DMS', None], ['DMS', 'RSC'], ['DMS', None], ['pDS', 'RSC']],
        'Brain_Region_Schema': [BRAIN_REGION_PAIR_SCHEMA] * 4,
    }

    region, changed = update_retained_lfp_region(dataset, 1, 'RSP')
    assert region == 'RSC'
    assert changed == 1
    assert dataset['Brain_Region'] == [
        ['DMS', None], ['DMS', 'RSC'], ['DMS', None], ['pDS', 'RSC']]

    region, changed = update_retained_lfp_region(dataset, 1, 'DLS')
    assert region == 'DLS'
    assert changed == 1
    assert dataset['Brain_Region'] == [
        ['DMS', None], ['DMS', 'DLS'], ['DMS', None], ['pDS', 'RSC']]


def test_versioned_region_map_and_master_annotation_are_per_cell():
    master = pd.DataFrame({
        'Mouse_ID': ['M1'] * 5,
        'Cell_counter': [1, 1, 2, 2, 3],
        'Sweep_type': ['Characterization', 'GoNoGo', 'Characterization',
                       'Whitenoise', 'Characterization'],
        'Brain_Region': [
            ['DMS', None], ['DMS', 'RSP'],
            ['RSC', None], ['RSC', None], ['DMS', None]],
        'Brain_Region_Schema': [BRAIN_REGION_PAIR_SCHEMA] * 5,
    })
    region_map = recording_region_map_from_master(master)
    mapped = region_map.set_index('Cell_counter')
    assert mapped.loc[1, 'Whole_Cell_Brain_Region'] == 'DMS'
    assert mapped.loc[1, 'LFP_Brain_Region'] == 'RSC'
    assert mapped.loc[2, 'Whole_Cell_Brain_Region'] == 'RSC'
    assert pd.isna(mapped.loc[2, 'LFP_Brain_Region'])
    assert set(region_map['Metadata_Source']) == {'pair_v2'}

    annotated = annotate_master_with_recording_regions(master, region_map)
    assert annotated.loc[annotated['Cell_counter'] == 1,
                         'LFP_Brain_Region'].eq('RSC').all()
    annotated_twice = annotate_master_with_recording_regions(
        annotated, region_map)
    assert 'LFP_Brain_Region' in annotated_twice.columns
    assert not any(col.endswith(('_x', '_y')) for col in annotated_twice.columns)


def test_old_json_then_legacy_region_fallback_remains_supported():
    info = pd.DataFrame({
        'Brain Region': ['DMS', 'RSP'],
        'Notes': ['Whole cell', 'LFP'],
        'Cells': ['1-2', '1-2'],
    })
    raw = recording_catalog_to_json(info, mouse_id='OLDJSON')
    json_master = pd.DataFrame({
        'Mouse_ID': ['OLDJSON'] * 2, 'Cell_counter': [1, 2],
        'Brain_Region': [['DMS', 'RSP']] * 2,
        'Recording_Info_JSON': [raw] * 2,
        'Sweep_type': ['GoNoGo'] * 2,
    })
    resolved = recording_region_map_from_master(json_master)
    assert set(resolved['Whole_Cell_Brain_Region']) == {'DMS'}
    assert set(resolved['LFP_Brain_Region']) == {'RSC'}
    assert set(resolved['Metadata_Source']) == {'recording_json'}

    legacy_master = json_master.drop(columns=['Recording_Info_JSON']).copy()
    legacy_master['Mouse_ID'] = 'LEGACY'
    legacy = recording_region_map_from_master(legacy_master)
    assert set(legacy['Whole_Cell_Brain_Region']) == {'DMS'}
    assert set(legacy['LFP_Brain_Region']) == {'RSC'}
    assert set(legacy['Metadata_Source']) == {'legacy_brain_region'}


def test_legacy_stringified_region_pair_matches_scalar_whole_region():
    master = pd.DataFrame({
        'Mouse_ID': ['MTH054', 'MTH054'],
        'Cell_counter': [1, 1],
        'Sweep_type': ['Characterization', 'GoNoGo'],
        'Brain_Region': ['DMS', "['DMS', 'RSP']"],
    })

    resolved = recording_region_map_from_master(master)

    assert resolved.loc[0, 'Whole_Cell_Brain_Region'] == 'DMS'
    assert resolved.loc[0, 'LFP_Brain_Region'] == 'RSC'
    assert resolved.loc[0, 'Metadata_Source'] == 'legacy_brain_region'


def test_new_pair_conflict_with_old_json_raises_instead_of_guessing():
    info = pd.DataFrame({
        'Brain Region': ['RSC'], 'Notes': ['Whole cell'], 'Cells': ['1']})
    raw = recording_catalog_to_json(info, mouse_id='M1')
    master = pd.DataFrame({
        'Mouse_ID': ['M1'], 'Cell_counter': [1],
        'Sweep_type': ['Characterization'],
        'Brain_Region': [['DMS', None]],
        'Brain_Region_Schema': [BRAIN_REGION_PAIR_SCHEMA],
        'Recording_Info_JSON': [raw],
    })
    with pytest.raises(ValueError, match='brain-region conflict'):
        recording_region_map_from_master(master)


def test_partial_migration_uses_new_whole_and_legacy_lfp_positions():
    master = pd.DataFrame({
        'Mouse_ID': ['MIXED', 'MIXED'], 'Cell_counter': [1, 1],
        'Sweep_type': ['Characterization', 'GoNoGo'],
        'Brain_Region': [['DMS', None], ['DMS', 'RSP']],
        'Brain_Region_Schema': [BRAIN_REGION_PAIR_SCHEMA, None],
    })
    resolved = recording_region_map_from_master(master)
    assert resolved.loc[0, 'Whole_Cell_Brain_Region'] == 'DMS'
    assert resolved.loc[0, 'LFP_Brain_Region'] == 'RSC'
    assert resolved.loc[0, 'Metadata_Source'] == (
        'pair_v2+legacy_brain_region')


def test_lfp_normalization_and_signed_early_metric():
    fs = 1000
    time = np.arange(3001) / fs - 1.0
    trial = np.full(time.shape, 5.0)
    trial[(time >= 0.020) & (time < 0.050)] = 2.0

    normalized = normalize_lfp_trials([trial], [-1.0, 2.0], fs=fs)
    assert len(normalized) == 1
    baseline = normalized[0][(time >= -0.2) & (time < 0.0)]
    np.testing.assert_allclose(baseline, 0.0)

    metrics = compute_lfp_metrics(normalized, fs=fs, baseline_sec=1.0)
    assert metrics['early_dVm'] == pytest.approx(-3.0)
    assert np.isnan(metrics['firing_rate'])
    assert metrics['n_trials'] == 1

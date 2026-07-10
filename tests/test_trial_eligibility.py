import pandas as pd

from sippylab_analysis import analysis_plotting
from sippylab_analysis.analysis_helpers import (
    eligibility_record,
    qualified_cell_count,
    qualify_cells,
    write_task_eligibility_csv,
)


def _cells(counts):
    return pd.DataFrame({
        'Mouse_ID': ['M1', 'M1', 'M2'],
        'Cell_counter': [1, 2, 1],
        'Cell_type': ['D1', 'D2', 'D1'],
        'Behavior_Category': ['Naive', 'Naive', 'Expert'],
        'Hit_trial': counts,
    })


def test_qualification_boundary_and_missing_counts():
    qualified, audit = qualify_cells(
        _cells([4, 5, None]), 'Hit_trial', 5,
        'GoNoGo', 'VmByOutcome', 'Hit')

    assert qualified[['Mouse_ID', 'Cell_counter']].values.tolist() == [['M1', 2]]
    assert audit['observed_trials'].tolist() == [4, 5, 0]
    assert audit['qualified'].tolist() == [False, True, False]
    assert audit['qualification_reason'].tolist() == [
        'below_min_trials', 'qualified', 'below_min_trials']


def test_conditions_qualify_independently_and_pairs_use_both_counts():
    row = {'Mouse_ID': 'M1', 'Cell_counter': 1, 'Cell_type': 'D1',
           'Behavior_Category': 'Expert'}
    hit = eligibility_record('GoNoGo', 'VmByOutcome', 'Hit', row, 7, 5)
    miss = eligibility_record('GoNoGo', 'VmByOutcome', 'Miss', row, 3, 5)
    pair = eligibility_record(
        'GoNoGo', 'VmPairedOutcome', 'Hit_vs_Miss', row, min(7, 3), 5)

    assert hit['qualified'] is True
    assert miss['qualified'] is False
    assert pair['qualified'] is False
    assert qualified_cell_count([hit, miss, pair]) == 1


def test_task_csv_replaces_one_analysis_and_preserves_others(tmp_path):
    row = {'Mouse_ID': 'M1', 'Cell_counter': 1, 'Cell_type': 'D1',
           'Behavior_Category': 'Naive'}
    vm_old = eligibility_record(
        'GoNoGo', 'VmByOutcome', 'Hit', row, 4, 5)
    lick = eligibility_record(
        'GoNoGo', 'VmAtSpontaneousLick', 'SpontaneousLick', row, 6, 5)
    path = write_task_eligibility_csv(
        [vm_old, lick], tmp_path, 'GoNoGo',
        analyses=['VmByOutcome', 'VmAtSpontaneousLick'])

    vm_new = eligibility_record(
        'GoNoGo', 'VmByOutcome', 'Hit', row, 8, 5)
    write_task_eligibility_csv(
        [vm_new], tmp_path, 'GoNoGo', analyses=['VmByOutcome'])

    result = pd.read_csv(path)
    assert len(result) == 2
    assert result.loc[result['analysis'] == 'VmByOutcome',
                      'observed_trials'].item() == 8
    assert result.loc[result['analysis'] == 'VmAtSpontaneousLick',
                      'observed_trials'].item() == 6


def test_behavior_panels_use_metric_specific_denominators(tmp_path, monkeypatch):
    plotted = {}

    def _capture(df_naive, df_expert, col, save_name_base, **_kwargs):
        plotted[col] = {
            'ids': set(zip(
                pd.concat([df_naive, df_expert])['Mouse_ID'],
                pd.concat([df_naive, df_expert])['Cell_counter'])),
            'filename': save_name_base,
        }

    monkeypatch.setattr(analysis_plotting, 'behavior_metric_plot', _capture)
    cells = pd.DataFrame({
        'Mouse_ID': ['M1', 'M1', 'M2'],
        'Cell_counter': [1, 2, 1],
        'Cell_type': ['D1', 'D1', 'D1'],
        'Behavior_Category': ['Naive', 'Expert', 'Expert'],
        'n_Go_total': [5, 4, 8],
        'n_NoGo_total': [4, 7, 8],
        'Hit_trial': [5, 6, 3],
        'Hit_rate': [0.6, 0.5, 0.7],
        'FA_rate': [0.2, 0.3, 0.1],
        'dprime': [1.0, 0.8, 1.5],
        'response_time_s': [0.3, 0.4, 0.2],
    })

    analysis_plotting.run_behavioral_characterization(
        cells, tmp_path, restrict_to=['D1'], min_trials=5,
        preview=False, save_figures=False, save_svg=False, save_png=False)

    assert plotted['Hit_rate']['ids'] == {('M1', 1), ('M2', 1)}
    assert plotted['FA_rate']['ids'] == {('M1', 2), ('M2', 1)}
    assert plotted['dprime']['ids'] == {('M2', 1)}
    assert plotted['response_time_s']['ids'] == {('M1', 1), ('M1', 2)}
    assert all('QualifiedCells' in item['filename'] for item in plotted.values())

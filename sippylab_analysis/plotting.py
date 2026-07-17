# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""Plotting + small stats helpers."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from .config import WS_FS
from .ephys_processing import remove_aps_and_interpolate


def classify_expertise(group_name):
    """Parses the 'Group' column to explicitly tag Expert vs Naive"""
    group_str = str(group_name).lower()
    if 'expert' in group_str: 
        return 'Expert'
    elif 'naive' in group_str: 
        return 'Naive'
    else: 
        return 'Other'


def get_mean_sem_n(list_of_arrays):
    """Calculates Mean, SEM, and N from a list of numpy arrays."""
    valid_arrays = [x for x in list_of_arrays if isinstance(x, np.ndarray) and x.size > 0]
    n_samples = len(valid_arrays)
    if n_samples == 0: return None, None, 0
        
    stacked_matrix = np.vstack(valid_arrays)
    
    return np.mean(stacked_matrix, axis=0), stats.sem(stacked_matrix, axis=0, nan_policy='omit'), n_samples


def safe_sem(array_series):
    # 1. Filter out the NaNs and empty arrays (keep only arrays with actual trace data)
    valid_arrays = [arr for arr in array_series if isinstance(arr, np.ndarray) and np.size(arr) > 100]
    
    # 2. If we don't have enough valid cells to calculate an error bar, return an empty trace
    if len(valid_arrays) < 2:
        return np.zeros(10001) # Returns a flat line if SEM is impossible
        
    # 3. Stack the clean arrays and calculate SEM
    stacked = np.vstack(valid_arrays)
    return stats.sem(stacked, axis=0)


def dataplotting(data_dict, m_id, cell, cell_type, path, timerange, sweep): 
    for b_group in data_dict:
        for r_group in data_dict[b_group]:
            data = data_dict[b_group][r_group]
            if r_group != 'lick':
                if not data:
                    print(f'Group {b_group}_{r_group} does not exist.')
                else:
                    print(f'Group {b_group}_{r_group} exists.')
                    time = np.arange(len(data[0])) / ws_fs - baseline
                    for j in time_list:
                        data_normalized = []
                        time_index = np.where((time >= timerange[j][0]) & (time <= (timerange[j][1]+1/ws_fs)))[0]
                        time_short = time[time_index]
                        time_base_index = np.where((time >= -0.2) & (time <= (0+1/ws_fs)))[0]
                        
                        subfolder = os.path.join(path, f'{cell_type}_{int(cell)}_sweep_{int(sweep)}')
                        if not os.path.exists(subfolder):
                            os.makedirs(subfolder)
                        
                        plt.rcParams['svg.fonttype'] = 'none'
                        plt.rcParams["figure.figsize"] = (10, 5)
                        fig, ax = plt.subplots()
                        for i in range(len(data)):
                            base_mean = np.mean(data[i][time_base_index])
                            traces = data[i][time_index] - base_mean
                            v_cleaned, peaks, thresh_idx, trough_idx = remove_aps_and_interpolate(v_data=traces, 
                                                                                                  sampling_rate=20000, 
                                                                                                  cell_type=cell_type)
                            data_normalized.append(v_cleaned)
                            ax.plot(time_short, traces, color='gray', alpha=0.2) 
                            
                        mean_short = np.mean(data_normalized, axis=0)
                        ax.plot(time_short, mean_short, color='k')
                        
                        if r_group == 'vm':
                            ax.set(ylabel='Vm (mV)')
                            ax.set_ylim(np.min(mean_short)-5, np.max(mean_short)+5)   
                        elif r_group == 'lfp':
                            ax.set(ylabel='LFP (μV)')
                            ax.set_ylim(np.min(mean_short)-100, np.max(mean_short)+100)   
                         
                        ax.set(xlabel='Time (s)')
                        # ADD SWEEP TO THE FILENAME HERE so they stop overwriting each other
                        f_name = f'{m_id}_{int(cell)}_{cell_type}_sweep_{int(sweep)}_{j}_{b_group}_{r_group}_trial_{i}.png'
                        plt.tight_layout()
                        plt.savefig(os.path.join(subfolder, f_name), dpi=300,
                                    bbox_inches='tight', pad_inches=0.2)
                        plt.close(fig) # Passing 'fig' here is safer to ensure memory clears
            else:
                continue
    print('Figures have been saved completely')

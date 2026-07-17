# -*- coding: utf-8 -*-
"""
run_intermediate_structure.py  -  DATA INGESTION entry point.

Replaces the top (function-definition) part of Intermediate_structure_v2_06032026.py.
All shared functions now come from the package, so you only keep the PROCEDURAL
ingestion loop here.

Bonsai: align_gostate_behavior now normalizes OLD and NEW formats automatically,
so this single script ingests both Bonsai versions.
"""
import os
import re
import numpy as np
import pandas as pd
import datetime
import h5py

from PyQt5.QtWidgets import  QApplication, QFileDialog
from collections import defaultdict
from pathlib import Path
from sippylab_analysis.config import *
from sippylab_analysis.io_utils import (camera_sort_priority, decode_data,
                                        normalize_bonsai_dataframe, make_windows_safe_path)
from sippylab_analysis import loadDataFile   # vendored pywavesurfer reader for WaveSurfer .h5
from sippylab_analysis.ephys_processing import (process_and_append_sweeps, wsdata_reader,
    Rheobase_AP_viewer, Intrinsic_property_analyzer, F_I_Curved, AP_analyzer,
    remove_aps_and_interpolate_legacy, datasortedbytime_v2, ws_channel_factors)
from sippylab_analysis.behavior_alignment import align_gostate_behavior
from sippylab_analysis.interactive_preview import (intrinsic_plotting_preview,
                                                   intrinsic_qc_preview, Behavior_ephys_preview)
from sippylab_analysis.bonsai_convert import convert_bonsai_session
from sippylab_analysis.analysis_helpers import (
    BRAIN_REGION_PAIR_SCHEMA, canonical_brain_region,
    make_brain_region_pair, update_retained_lfp_region)
# --- Tunable analysis parameters ---
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--d2_threshold', type=float, default=5.0,
                    help="vm_diff (mV) above which an MSN is typed D2, else D1")
args, _ = parser.parse_known_args()
OPTOPATCH_D2_THRESHOLD_MV = args.d2_threshold


def _ws_order(path):
    """Chronological sort key for a WaveSurfer filename.

    Filenames look like ``MTH098_2_0038.h5`` or ``MTH098_3_0001-0030.h5``.
    Order primarily by the cell number (``split('_')[1]`` -> 2, 3, ...) and
    secondarily by the sweep number; for a range name use the START of the
    range (``'0001-0030'`` -> 1). This reproduces acquisition order
    (``_2_`` before ``_3_``; ``0038`` before ``0039``; ``0001-0030`` before
    ``0031-0035``) and, unlike file creation time, is immune to copies/moves
    that reset the filesystem timestamp.
    """
    parts = os.path.basename(path).split('_')
    cell = int(parts[1])
    sweep = int(os.path.splitext(parts[2])[0].split('-')[0])
    return (cell, sweep)


def _prompt_brain_region(label, default=None):
    """Ask for one required canonical brain-region value in script mode."""
    default = canonical_brain_region(default)
    default_text = f" (default {default})" if default else ""
    while True:
        raw = input(f"{label}{default_text}: ").strip()
        region = canonical_brain_region(raw or default)
        if region is not None:
            return region
        print("Brain region is required; please type a region name.")


def check_camera_frame_rate(cam_df, expected_hz, label, tol_frac=0.05):
    """Sanity-check that a `VideoTimestamps_cam*.csv` was recorded near its
    expected frame rate. NEW-acquisition layout only (expects `host_elapsed_s`
    = PC clock in s, and `camera_timestamp_ns` = camera hardware clock in ns).

    The rate is measured from `camera_timestamp_ns` (the camera's own clock —
    far steadier than the PC clock, so it's the authoritative recording rate);
    the PC-clock rate is also reported for comparison. Prints one OK/WARNING line
    and returns the measured camera-clock rate (Hz). Frame drops do not affect
    the rate estimate (it's frames-per-elapsed-time), only the `gaps>1.5x` count.
    """
    n = len(cam_df)
    if n < 2 or 'camera_timestamp_ns' not in cam_df.columns:
        print(f"   [frame-rate] {label}: cannot check "
              f"(n={n}, camera_timestamp_ns "
              f"{'present' if 'camera_timestamp_ns' in cam_df.columns else 'MISSING'})")
        return float('nan')
    cam_ns = cam_df['camera_timestamp_ns'].to_numpy(dtype='int64')
    cam_s = (cam_ns - cam_ns[0]) / 1e9
    cam_rate = (n - 1) / (cam_s[-1] - cam_s[0])
    host = cam_df['host_elapsed_s'].to_numpy(dtype=float)
    pc_rate = (n - 1) / (host[-1] - host[0])
    # Dropped-frame count is judged against the MEASURED rate (not expected), so
    # it stays meaningful even when the rate itself is wrong: a dropped frame
    # makes one interval ~2x the camera's own median interval.
    drops = int((np.diff(cam_s) > 1.5 / cam_rate).sum())
    off = abs(cam_rate - expected_hz) / expected_hz
    flag = "OK     " if off <= tol_frac else "WARNING"
    print(f"   [frame-rate] {flag} {label}: camera={cam_rate:.2f} Hz "
          f"(expected {expected_hz} Hz, {off*100:.1f}% off) | PC={pc_rate:.2f} Hz "
          f"| frames={n} | gaps>1.5x={drops}")
    return cam_rate


# ===========================================================================
# >>> PASTE YOUR INGESTION LOOP HERE <<<
# It is the PROCEDURAL part of Intermediate_structure_v2_06032026.py
# (everything AFTER the function definitions, ~line 609 to the end).
# Delete the duplicate `def ...` lines you copied - they're imported above now.
# ===========================================================================
#%% Read general information about the mouse and experiments
app = QApplication([])
print('Select Recording Sheet Files')
general_info_excel, _ = QFileDialog.getOpenFileNames(None, "Select File", r"\\research-cifs.nyumc.org\Research\sippylab\Data\Mao-Ting Hsu", "EXCEL Files (*.xlsx);;All Files (*.*)")
print(f"Selected file {general_info_excel}")
generalinfo = pd.read_excel(general_info_excel[0],sheet_name='Information')
pathtosave = os.path.dirname(general_info_excel[0])
path = os.path.basename(general_info_excel[0])

m_name = generalinfo['Mouse Name'][0]
m_DOB = str(generalinfo['DOB'][0].date())
m_strain = generalinfo['Strain'][0].split('x')
m_genotype = generalinfo['Genotype'][0].split(';')
brain_regions_list = [canonical_brain_region(x) for x in
                      generalinfo['Brain Region'].dropna().astype(str).to_list()]
brain_regions_list = [x for x in brain_regions_list if x is not None]
brain_region = ", ".join(brain_regions_list)
whole_region_default = brain_regions_list[0] if brain_regions_list else None
lfp_region_default = brain_regions_list[1] if len(brain_regions_list) > 1 else None
treatment = generalinfo['Treatment'][0]
m_sex = generalinfo['Sex'][0]
group = generalinfo['Group'][0]
#vial_ID = generalinfo['Vial #'][0]
admin = generalinfo['Administration'][0]
dose = generalinfo['Dose (mg/kg)'][0]
key_list = ['Mouse_ID','Mouse_DOB', 'Mouse_Strain','Mouse_Genotype','Mouse_sex','Group',
            'Date','Brain_Region','Brain_Region_Schema','Cell_counter','Cell_type','Treatment','Administration','Dose',
            'Sweep_counter', 'Sweep_type', 'Sweep_ws_sampling_rate','Sweep_ws_Currentinjection','Sweep_ws_Optical_stimulation',
            'Sweep_ws_Vm', 'Sweep_ws_LFP','Sweep_ws_licks', 'Sweep_ws_Syringe','Rheobase_pA','AP_1_2_width_ms','Resting_Membrane_Potential_mV',
                          'Membrane_Resistance_MΩ','F-I_curve','AP_peak_mV','AP_threshold_mV','Amplitude_mV',
                          'Peak_upstroke_mV_ms','Peak_downstroke_mV_ms','AP_waveform_data_mV','Voltage_Sag_mV',
            'Bonsai_StateTransitions', 'Trimmed_time', 'Video_name']
dataset = {}
for keys in key_list:
    if keys not in dataset:
        dataset[keys] = []
#%% Pre-check
print('Select Intrinsic Property Test Files')
ws_file_path, _ = QFileDialog.getOpenFileNames(None, "Select Intrinsic Property Test File", rf"\\research-cifs.nyumc.org\Research\sippylab\Data\Mao-Ting Hsu\{m_name}\In vivo recording\Data", "H5 Files (*.h5);;All Files (*.*)")
ws_file_path = sorted(ws_file_path, key=_ws_order)   # acquisition order, not dialog order
print(f"Selected file {ws_file_path}")
base_period = 0.5
inject_period = 0.5
post_period = 1
sweep_type = 'Characterization'

# find a grouped files with the same Neurons ID
grouped_files = {}
for filename in ws_file_path:
    n_id = os.path.basename(filename).split('_')[1]
    if n_id not in grouped_files:
        grouped_files[n_id] = []
    grouped_files[n_id].append(filename)

cell = 1 # adjust based one how many cells were recorded
ans = []
c_type = []
h_value = []
r_step = []   # NEW: chosen current step (pA) for membrane resistance per cell
whole_regions = []  # one accepted Whole-cell region, aligned with accepted_keys
for index, file_group in enumerate(list(grouped_files.keys())):
    filelist = grouped_files[file_group]
    if len(filelist) == 2:
        file1 = loadDataFile(filename=filelist[0], format_string='double' )
        file2 = loadDataFile(filename=filelist[1], format_string='double' )
        sample_rate = file1['header']['AcquisitionSampleRate'][0][0]
        # Unit-aware Vm scaling: read BEFORE the header is dropped (old files store
        # Vm in volts, newer ones in mV — see ephys_processing.ws_channel_factors).
        vm1 = ws_channel_factors(file1)['vm_to_mV']
        vm2 = ws_channel_factors(file2)['vm_to_mV']
        del file1['header']
        del file2['header']
        file1data = wsdata_reader(file1, vm_to_mV=vm1)
        file2data = wsdata_reader(file2, vm_to_mV=vm2)
        data_merged = np.concatenate((file1data,file2data))
        user_ans, cell_type, height_value = intrinsic_plotting_preview(
            data_merged, sample_rate, cell_id=len(c_type) + 1,
            brain_region_default=whole_region_default)
        if user_ans == 'YES':
            c_type.append(cell_type)
            h_value.append(height_value)
            # --- NEW: choose the current step for membrane resistance ---
            # Steps start at -200 pA and increment +25 pA per sweep.
            step_input = input(
                f"Cell {cell}: which current step (pA) to use for membrane "
                f"resistance? (default -200): ").strip()
            try:
                chosen_step = int(step_input) if step_input else -200
            except ValueError:
                print("Invalid entry, defaulting to -200 pA.")
                chosen_step = -200
            r_step.append(chosen_step)
            stored_cell = len(c_type)
            whole_regions.append(_prompt_brain_region(
                f"Cell {stored_cell}: Whole-cell brain region",
                whole_region_default))
            print(f'Cell {cell} will be included into dataset.')
        else:
            del grouped_files[file_group]
            print(f'Cell {cell} is not included into dataset.')
        cell = cell + 1
    else:
        file1 = loadDataFile(filename=filelist[0], format_string='double' )
        sample_rate = file1['header']['AcquisitionSampleRate'][0][0]
        vm1 = ws_channel_factors(file1)['vm_to_mV']   # before header is dropped
        del file1['header']
        data_merged = wsdata_reader(file1, vm_to_mV=vm1)
        user_ans, cell_type, height_value = intrinsic_plotting_preview(
            data_merged, sample_rate, cell_id=len(c_type) + 1,
            brain_region_default=whole_region_default)
        if user_ans == 'YES':
            c_type.append(cell_type)
            h_value.append(height_value)
            # --- NEW: choose the current step for membrane resistance ---
            step_input = input(
                f"Cell {cell}: which current step (pA) to use for membrane "
                f"resistance? (default -200): ").strip()
            try:
                chosen_step = int(step_input) if step_input else -200
            except ValueError:
                print("Invalid entry, defaulting to -200 pA.")
                chosen_step = -200
            r_step.append(chosen_step)
            stored_cell = len(c_type)
            whole_regions.append(_prompt_brain_region(
                f"Cell {stored_cell}: Whole-cell brain region",
                whole_region_default))
            print(f'Cell {cell} will be included into dataset.')
        else:
            del grouped_files[file_group]
            print(f'Cell {cell} is not included into dataset.')
        cell = cell + 1

# --- NEW: freeze the surviving keys so the Characterization loop stays in sync ---
# grouped_files was mutated with `del` above, so capture the accepted order now.
accepted_keys = list(grouped_files.keys())

# Sanity check: all four collectors must be the same length
print(f"Pre-check complete: "
      f"{len(c_type)} cell_types, {len(h_value)} heights, "
      f"{len(r_step)} r_steps, {len(whole_regions)} Whole-cell regions, "
      f"{len(accepted_keys)} accepted files")
if not (len(c_type) == len(h_value) == len(r_step) ==
        len(whole_regions) == len(accepted_keys)):
    raise RuntimeError("Pre-check collectors are out of sync; refusing to assign "
                       "cell metadata")
whole_region_by_cell = {
    index + 1: whole_regions[index] for index in range(len(accepted_keys))}
raw_cell_to_stored_cell = {
    str(raw_id): index + 1 for index, raw_id in enumerate(accepted_keys)}

#%% Read ws file - Characterization
base_period = 0.5
inject_period = 0.5
post_period = 1
sweep_type = 'Characterization'

cell = 1 # adjust based one how many cells were recorded
for index, file_group in enumerate(accepted_keys):
    filelist = grouped_files[file_group]
    if len(filelist) == 2:
        file1 = loadDataFile(filename=filelist[0], format_string='double' )
        file2 = loadDataFile(filename=filelist[1], format_string='double' )
        mod_timestamp = os.path.getmtime(filelist[0])
        date = str(datetime.datetime.fromtimestamp(mod_timestamp).date())
        sweep_counter = 1
        sample_rate = file1['header']['AcquisitionSampleRate'][0][0]
        # Unit-aware Vm scaling, read before the header is dropped.
        vm1 = ws_channel_factors(file1)['vm_to_mV']
        vm2 = ws_channel_factors(file2)['vm_to_mV']
        del file1['header']
        del file2['header']
        cur_ini = -200
        mouse_info = {
            'Mouse_ID': m_name,
            'Mouse_DOB': m_DOB,
            'Mouse_Strain': m_strain,
            'Mouse_Genotype': m_genotype,
            'Mouse_sex': m_sex,
            'Group': group,
            'Date': date,
            'Brain_Region': make_brain_region_pair(whole_regions[index], None),
            'Brain_Region_Schema': BRAIN_REGION_PAIR_SCHEMA,
            'Cell_counter': cell,
            'Cell_type':c_type[index],
            'Treatment': treatment,
            'Administration': admin,
            'Dose': dose,
            'Sweep_type': sweep_type
        }
        dataset, sweep_counter, cur_ini = process_and_append_sweeps(
        file_data=file1,
        dataset=dataset,
        sweep_counter=sweep_counter,
        cur_ini=cur_ini,
        sample_rate=sample_rate,
        base_period=base_period,
        inject_period=inject_period,
        post_period=post_period,
        metadata=mouse_info,
        vm_to_mV=vm1
        )
        dataset, sweep_counter, cur_ini = process_and_append_sweeps(
        file_data=file2,
        dataset=dataset,
        sweep_counter=sweep_counter,
        cur_ini=cur_ini,
        sample_rate=sample_rate,
        base_period=base_period,
        inject_period=inject_period,
        post_period=post_period,
        metadata=mouse_info,
        vm_to_mV=vm2
        )
        # Calculate intrinsic property
        v_data = np.array(dataset['Sweep_ws_Vm'][-2] + dataset['Sweep_ws_Vm'][-1])
        c_data = np.array(dataset['Sweep_ws_Currentinjection'][-2] + dataset['Sweep_ws_Currentinjection'][-1])
        rheo, wid_ave = Rheobase_AP_viewer(v_data, c_data, sampling_rate=sample_rate,height=h_value[index], celltype=c_type[index])
        chosen_step = r_step[index] if index < len(r_step) else -200
        resting_vm, R, vmsag = Intrinsic_property_analyzer(
            v_data, c_data, sampling_rate=sample_rate,
            peak_height=h_value[index], celltype=c_type[index],
            selected_current_pA=chosen_step)
        fi = F_I_Curved(v_data, c_data, sampling_rate = sample_rate,height = h_value[index])       
        # --- APPEND TO DATASET ---
        # 1. First, define the dictionary just like you did
        if wid_ave == None:
            spikes, ave = None, None
            amplitude = None # No APs, no amplitude
            meta_files = {'Rheobase_pA':rheo,'AP_1_2_width_ms':wid_ave,'Resting_Membrane_Potential_mV':resting_vm,
                          'Membrane_Resistance_MΩ':R,'F-I_curve':fi,'AP_peak_mV':None,'AP_threshold_mV':None,'Amplitude_mV':None,
                          'Peak_upstroke_mV_ms':None,'Peak_downstroke_mV_ms':None,'AP_waveform_data_mV':spikes,'Voltage_Sag_mV':vmsag}
        else:
            spikes, ave = AP_analyzer(v_data,c_data, rheo, dvdt_threshold=20, height=h_value[index], sampling_rate = sample_rate)
            amplitude = np.mean(ave['Amplitude_mV']) # Extract amplitude safely
            # Now meta_files grabs the exact average safely!
            meta_files = {
                'Rheobase_pA':rheo,
                'AP_1_2_width_ms':wid_ave,
                'Resting_Membrane_Potential_mV':resting_vm,
                'Membrane_Resistance_MΩ':R,
                'F-I_curve':fi,
                'AP_peak_mV': np.mean(ave['AP_peak_mV']),
                'AP_threshold_mV': np.mean(ave['AP_threshold_mV']),
                'Amplitude_mV': np.mean(ave['Amplitude_mV']),
                'Peak_upstroke_mV_ms': np.mean(ave['Peak_upstroke_mV_ms']),
                'Peak_downstroke_mV_ms': np.mean(ave['Peak_downstroke_mV_ms']),
                'AP_waveform_data_mV':spikes,
                'Voltage_Sag_mV':vmsag
            }
        # ==========================================
        # NEW: CALL THE QUICK QC POPUP
        # ==========================================
        user_qc = intrinsic_qc_preview(cell, rheo, wid_ave, resting_vm, amplitude)
        
        if user_qc == 'NO':
            print(f"⚠️ Cell {cell} intrinsic properties rejected. Appending None.")
            # Overwrite meta_files with None so bad data isn't saved
            meta_files = {
                'Rheobase_pA': None, 'AP_1_2_width_ms': None, 'Resting_Membrane_Potential_mV': None,
                'Membrane_Resistance_MΩ': None, 'F-I_curve': None, 'AP_peak_mV': None,
                'AP_threshold_mV': None, 'Amplitude_mV': None, 'Peak_upstroke_mV_ms': None,
                'Peak_downstroke_mV_ms': None, 'AP_waveform_data_mV': None, 'Voltage_Sag_mV': None
            }
        
        # Overwrite the last row for these specific keys
        for key, value in meta_files.items():
            if key in dataset:
                dataset[key][-1] = value
            else:
                total_rows = len(dataset['Mouse_ID']) 
                dataset[key] = [None] * (total_rows - 1) + [value]
                
        print(f'Cell {cell} has been processed.')
        cell = cell + 1
    else:
        file1 = loadDataFile(filename=filelist[0], format_string='double' )
        sample_rate = file1['header']['AcquisitionSampleRate'][0][0]
        mod_timestamp = os.path.getmtime(filelist[0])
        date = str(datetime.datetime.fromtimestamp(mod_timestamp).date())
        sweep_counter = 1
        vm1 = ws_channel_factors(file1)['vm_to_mV']   # before header is dropped
        del file1['header']
        cur_ini = -200
        mouse_info = {
            'Mouse_ID': m_name,
            'Mouse_DOB': m_DOB,
            'Mouse_Strain': m_strain,
            'Mouse_Genotype': m_genotype,
            'Mouse_sex': m_sex,
            'Group': group,
            'Date': date,
            'Brain_Region': make_brain_region_pair(whole_regions[index], None),
            'Brain_Region_Schema': BRAIN_REGION_PAIR_SCHEMA,
            'Cell_counter': cell,
            'Cell_type':c_type[index],
            'Treatment': treatment,
            'Administration': admin,
            'Dose': dose,
            'Sweep_type': sweep_type
        }
        dataset, sweep_counter, cur_ini = process_and_append_sweeps(
        file_data=file1,
        dataset=dataset,
        sweep_counter=sweep_counter,
        cur_ini=cur_ini,
        sample_rate=sample_rate,
        base_period=base_period,
        inject_period=inject_period,
        post_period=post_period,
        metadata=mouse_info,
        vm_to_mV=vm1
        )
        # Calculate intrinsic property
        v_data = np.array(dataset['Sweep_ws_Vm'][-1])
        c_data = np.array(dataset['Sweep_ws_Currentinjection'][-1])
        rheo, wid_ave = Rheobase_AP_viewer(v_data, c_data, sampling_rate=sample_rate,height=h_value[index], celltype=c_type[index])
        chosen_step = r_step[index] if index < len(r_step) else -200
        resting_vm, R, vmsag = Intrinsic_property_analyzer(
            v_data, c_data, sampling_rate=sample_rate,
            peak_height=h_value[index], celltype=c_type[index],
            selected_current_pA=chosen_step)
        fi = F_I_Curved(v_data, c_data, sampling_rate = sample_rate,height = h_value[index])
        
        # --- APPEND TO DATASET ---
        # 1. First, define the dictionary just like you did
        if wid_ave == None:
            spikes, ave = None, None
            amplitude = None # No APs, no amplitude
            meta_files = {'Rheobase_pA':rheo,'AP_1_2_width_ms':wid_ave,'Resting_Membrane_Potential_mV':resting_vm,
                          'Membrane_Resistance_MΩ':R,'F-I_curve':fi,'AP_peak_mV':None,'AP_threshold_mV':None,'Amplitude_mV':None,
                          'Peak_upstroke_mV_ms':None,'Peak_downstroke_mV_ms':None,'AP_waveform_data_mV':spikes,'Voltage_Sag_mV':vmsag}
        else:
            spikes, ave = AP_analyzer(v_data,c_data, rheo, dvdt_threshold=20, height=h_value[index], sampling_rate = sample_rate)
            amplitude = np.mean(ave['Amplitude_mV']) # Extract amplitude safely
            meta_files = {
                'Rheobase_pA':rheo,
                'AP_1_2_width_ms':wid_ave,
                'Resting_Membrane_Potential_mV':resting_vm,
                'Membrane_Resistance_MΩ':R,
                'F-I_curve':fi,
                'AP_peak_mV': np.mean(ave['AP_peak_mV']),
                'AP_threshold_mV': np.mean(ave['AP_threshold_mV']),
                'Amplitude_mV': np.mean(ave['Amplitude_mV']),
                'Peak_upstroke_mV_ms': np.mean(ave['Peak_upstroke_mV_ms']),
                'Peak_downstroke_mV_ms': np.mean(ave['Peak_downstroke_mV_ms']),
                'AP_waveform_data_mV':spikes,
                'Voltage_Sag_mV':vmsag
            }
        # ==========================================
        # NEW: CALL THE QUICK QC POPUP
        # ==========================================
        user_qc = intrinsic_qc_preview(cell, rheo, wid_ave, resting_vm, amplitude)
        
        if user_qc == 'NO':
            print(f"⚠️ Cell {cell} intrinsic properties rejected. Appending None.")
            # Overwrite meta_files with None so bad data isn't saved
            meta_files = {
                'Rheobase_pA': None, 'AP_1_2_width_ms': None, 'Resting_Membrane_Potential_mV': None,
                'Membrane_Resistance_MΩ': None, 'F-I_curve': None, 'AP_peak_mV': None,
                'AP_threshold_mV': None, 'Amplitude_mV': None, 'Peak_upstroke_mV_ms': None,
                'Peak_downstroke_mV_ms': None, 'AP_waveform_data_mV': None, 'Voltage_Sag_mV': None
            }
        
        # Overwrite the last row for these specific keys
        for key, value in meta_files.items():
            if key in dataset:
                dataset[key][-1] = value
            else:
                total_rows = len(dataset['Mouse_ID']) 
                dataset[key] = [None] * (total_rows - 1) + [value]
                
        print(f'Cell {cell} has been processed.')
        cell = cell + 1

#%% Read ws file - Optopatcher
print('Select Optical Stimulation Files')
ws_file_path, _ = QFileDialog.getOpenFileNames(None, "Select File", rf"\\research-cifs.nyumc.org\Research\sippylab\Data\Mao-Ting Hsu\{m_name}\In vivo recording\Data", "H5 Files (*.h5);;All Files (*.*)")
ws_file_path = sorted(ws_file_path, key=_ws_order)   # acquisition order, not dialog order
print(f"Selected file {ws_file_path}")
sweep_type = 'Optopatch'
# find a grouped files with the same Neurons ID
grouped_files = {}
for filename in ws_file_path:
    n_id = os.path.basename(filename).split('_')[1]
    if n_id not in grouped_files:
        grouped_files[n_id] = []
    grouped_files[n_id].append(filename)
cell = 1
c_type_id = []
for index, file_group in enumerate(accepted_keys):
    filelist = grouped_files[file_group]
    for filename in filelist:
        file = loadDataFile(filename=filename, format_string='double' )
        sample_rate = file['header']['AcquisitionSampleRate'][0][0]
        # Unit-aware Vm scaling, read before the header is dropped.
        vm_to_mV = ws_channel_factors(file)['vm_to_mV']
        del file['header']
        file_data = []
        file_opto = []
        for sweep in file:
            file_data = file_data + list(file[sweep]['analogScans'][0]*vm_to_mV)
            file_opto = file_opto + list(file[sweep]['analogScans'][1])
        #cell_type = opto_plotting_preview(file_data, sample_rate)
        # --- THE GATEKEEPER ---
        if c_type[index] != 'MSN':
            cell_type = c_type[index]
            print(f"Cell {cell} was manually classified as '{c_type[index]}'. Skipping Optopatch math.")
        else:
            geno_split = m_genotype[0].split(':')[1][1]
            if geno_split == '+':
                vm = np.array(file_data)
                opto = np.array(file_opto)
                vm_nolight = vm[np.where(opto < 1)[0]]
                vm_light = vm[np.where(opto > 1)[0]]
                vm_diff = np.mean(vm_light) - np.mean(vm_nolight)
                
                cell_type = 'D2' if vm_diff > OPTOPATCH_D2_THRESHOLD_MV else 'D1'
                    
                for idx, c in enumerate(dataset['Cell_counter']):
                    # FIXED: Added the Mouse_ID check here so it doesn't overwrite older mice
                    if c == cell and dataset['Sweep_type'][idx] == 'Characterization': 
                        dataset['Cell_type'][idx] = cell_type
                        print(f"Cell {cell} updated to {cell_type}")
        
            else:
                print('D2-Ai32 negative mouse')
                cell_type = 'Undetermined MSN'
                for idx, c in enumerate(dataset['Cell_counter']):
                    if c == cell and dataset['Sweep_type'][idx] == 'Characterization': 
                        dataset['Cell_type'][idx] = cell_type
        c_type_id.append(cell_type)
        mouse_info = {
            'Mouse_ID': m_name,
            'Mouse_DOB': m_DOB,
            'Mouse_Strain': m_strain,
            'Mouse_Genotype': m_genotype,
            'Mouse_sex': m_sex,
            'Group': group,
            'Date': date,
            'Brain_Region': make_brain_region_pair(
                whole_region_by_cell[cell], None),
            'Brain_Region_Schema': BRAIN_REGION_PAIR_SCHEMA,
            'Cell_counter': cell,
            'Cell_type':cell_type,
            'Treatment': treatment,
            'Administration': admin,
            'Dose': dose,
            'Sweep_type': sweep_type
            }
        for j, c in enumerate(dataset['Cell_counter']):
            if c == cell:
                sweep_counter = dataset['Sweep_counter'][j] + 1
        meta_files = {
            'Mouse_ID': mouse_info.get('Mouse_ID'),
            'Mouse_DOB': mouse_info.get('Mouse_DOB'),
            'Mouse_Strain': mouse_info.get('Mouse_Strain'),
            'Mouse_Genotype': mouse_info.get('Mouse_Genotype'),
            'Mouse_sex': mouse_info.get('Mouse_sex'),
            'Group': mouse_info.get('Group'),
            'Date': mouse_info.get('Date'),
            'Brain_Region': mouse_info.get('Brain_Region'),
            'Brain_Region_Schema': mouse_info.get('Brain_Region_Schema'),
            'Cell_counter': mouse_info.get('Cell_counter'),
            'Cell_type':mouse_info.get('Cell_type'),
            'Treatment': mouse_info.get('Treatment'),
            'Administration':mouse_info.get('Administration'),
            'Dose': mouse_info.get('Dose'),
            'Sweep_type': mouse_info.get('Sweep_type'),
            'Sweep_counter': sweep_counter,
            'Sweep_ws_sampling_rate': sample_rate,
            'Sweep_ws_Optical_stimulation': file_opto,
            'Sweep_ws_Vm': file_data,
        }
            
        # Append to the main dataset, filling with None if the column is missing
        for key in dataset.keys():
            if key in meta_files:
                dataset[key].append(meta_files[key])
            else:
                dataset[key].append(None)
        cell = cell + 1
#%% Read ws file - Sound
print('Select Wavesurfer Recording Files during Behaviors.')
ws_file_path, _ = QFileDialog.getOpenFileNames(None, "Select File", rf"\\research-cifs.nyumc.org\Research\sippylab\Data\Mao-Ting Hsu\{m_name}\In vivo recording\Data", "H5 Files (*.h5);;All Files (*.*)")
ws_file_path = sorted(ws_file_path, key=_ws_order)   # acquisition order, not dialog order
print('Select Bonsai Recording Path for Behavioral Analysis.')
bonsai_path = QFileDialog.getExistingDirectory(None, "Select Directory", rf"\\research-cifs.nyumc.org\Research\sippylab\Data\Mao-Ting Hsu\{m_name}\In vivo recording\Bonsai")

# --- NEW: Optional Bonsai format conversion ---
convert_ans = input("Do you want to convert OLD-format Bonsai folders to NEW format? (YES/NO): ").strip().upper()
if convert_ans == 'YES':
    import os
    for root, dirs, files in os.walk(bonsai_path):
        if any(f in files for f in ('GoTone_StateTransitions.csv', 'StateTransitions.csv')):
            convert_bonsai_session(root)
    print("Bonsai conversion complete.")
else:
    print("Skipping Bonsai conversion.")
# ----------------------------------------------

sound_idx = {'GoNoGo':list(range(29,32,1)),
             'Whitenoise':list(range(15,19,1)),
             'Chords':list(range(2,10,1))}

base_folder = Path(bonsai_path)
cam_id = ['cam0', 'cam1', 'camera0', 'camera1']
video_extensions = ('.mp4', '.avi', '.mov', '.mkv')

videos_by_folder = defaultdict(list)

# 3. Group the videos by their subfolders
for item in base_folder.rglob('*'):
    if item.is_file() and item.suffix.lower() in video_extensions:
        if any(cam in item.name.lower() for cam in cam_id):
            
            parent_folder = str(item.parent)
            videos_by_folder[parent_folder].append(str(item))

# 4. Sort the videos INSIDE each folder's list
for folder in videos_by_folder:
    videos_by_folder[folder].sort(key=camera_sort_priority)

# 5. Sort the dictionary CHRONOLOGICALLY by the timestamp embedded in each
# folder name (e.g. ...\2026-03-18T16_04_15\...), NOT alphabetically by path.
# Alphabetical path order can disagree with recording order; chronological order
# keeps the folders aligned with the time-ordered WaveSurfer files paired below.
_TS_RE = re.compile(r'(\d{4})-(\d{2})-(\d{2})[T_](\d{2})[_:-](\d{2})[_:-](\d{2})')

def _folder_timestamp(folder_path, videos):
    """Timestamp key for a folder. Prefer the stamp in the folder name; fall back
    to the Camera0 video filename inside it (e.g. 'Camera0_2026-03-18T16_04_15');
    if neither has one, sort it last by path so this never raises."""
    candidates = [os.path.basename(os.path.normpath(folder_path))]
    candidates += [os.path.basename(v) for v in videos]
    for text in candidates:
        m = _TS_RE.search(text)
        if m:
            return (0, datetime.datetime(*map(int, m.groups())))
    return (1, os.path.basename(os.path.normpath(folder_path)))

videos_by_folder = dict(sorted(videos_by_folder.items(),
                               key=lambda kv: _folder_timestamp(kv[0], kv[1])))

                
# Map each behavior filename's raw neuron ID to the SAME stored Cell_counter
# assigned to its accepted Characterization record. Never renumber behavior
# files independently: a rejected pre-check cell would shift every later cell.
n_index = []
for filename in ws_file_path:
    raw_id = str(os.path.basename(filename).split('_')[1])
    if raw_id not in raw_cell_to_stored_cell:
        raise RuntimeError(
            f"Behavior/Characterization cell-ID mismatch: raw cell {raw_id!r} "
            "has no accepted pre-check region mapping")
    n_index.append(int(raw_cell_to_stored_cell[raw_id]))
c_index = [cell_id - 1 for cell_id in n_index]
   
lfp_gain = 10
ans = []
keep = []
lfp_region_by_cell = {}


def _set_lfp_region_for_cell(cell_id, region):
    """Cache an LFP-region edit and keep prior retained rows consistent."""
    canonical, changed = update_retained_lfp_region(dataset, cell_id, region)
    lfp_region_by_cell[int(cell_id)] = canonical
    if changed:
        print(f"Updated LFP brain region for cell {int(cell_id)} to "
              f"{canonical} in {changed} previously retained sweep(s).")
    return canonical


print(f"Found {len(videos_by_folder)} folders containing videos.")
if len(videos_by_folder) == 0:
    print("WARNING: No videos found! The processing loop is being skipped.")
for i, folders in enumerate(videos_by_folder.keys()):
    cell = int(n_index[i])
    if cell not in whole_region_by_cell:
        raise RuntimeError(
            f"Cell {cell} has no accepted Characterization brain-region mapping")
    file = loadDataFile(filename=ws_file_path[i], format_string='double' )
    # Unit-aware Vm/LFP scaling, read BEFORE the header is dropped below. Older
    # recordings store Vm/LFP in volts; newer ones declare mV (with the amplifier
    # gain folded into AIChannelScales). See ephys_processing.ws_channel_factors.
    # NOTE: the true LFP amplifier gain is config.LFP_GAIN (=100). The local
    # `lfp_gain = 10` above is a legacy name: the old formula `V * 100000/lfp_gain`
    # equals `V * 1e6/100`, i.e. it already assumed a gain of 100.
    _ws_factors = ws_channel_factors(file)   # uses VM_GAIN=10, LFP_GAIN=100
    vm_to_mV = _ws_factors['vm_to_mV']
    lfp_to_uV = _ws_factors['lfp_to_uV']

    # UPDATED SOUNDS CSV LOADER: Handles the new header structure
    sounds_df = pd.read_csv(os.path.join(folders, 'sounds.csv'))
    sounds = sounds_df['sound_index'].to_numpy()

    sample_rate = file['header']['AcquisitionSampleRate'][0][0]
    videos = videos_by_folder[folders]
    
    # ==============================================================
    # UPDATED CAMERA TIMESTAMPS: 
    # Directly grabbing host_elapsed_s (Perfectly aligned with States)
    # ==============================================================
    cam0_df = pd.read_csv(os.path.join(folders, 'VideoTimestamps_cam0.csv'))
    cam0_corrected_time = cam0_df['host_elapsed_s'].to_numpy()
    cam0_fs = np.round(1 / np.mean(np.diff(cam0_corrected_time)), decimals=0)
    
    cam1_df = pd.read_csv(os.path.join(folders, 'VideoTimestamps_cam1.csv'))
    cam1_corrected_time = cam1_df['host_elapsed_s'].to_numpy()
    cam1_fs = np.round(1 / np.mean(np.diff(cam1_corrected_time)), decimals=0)
    # ==============================================================

    # --- frame-rate sanity check (new-acquisition layout) ---------
    # Verify each camera recorded near its expected rate (CAM0_FS / CAM1_FS from
    # config). A WARNING here means the session's camera ran off its set rate.
    print(f"   {os.path.basename(folders)}")
    check_camera_frame_rate(cam0_df, CAM0_FS, 'cam0')
    check_camera_frame_rate(cam1_df, CAM1_FS, 'cam1')
    # ==============================================================

    del file['header']
    for sweep in file:
        file_vm = list(file[sweep]['analogScans'][0]*vm_to_mV)    # mV
        file_lfp = list(file[sweep]['analogScans'][1]*lfp_to_uV)  # uV
        file_sound = list(file[sweep]['analogScans'][2])
        file_licks = list(file[sweep]['analogScans'][3])
        ws_data = {'Vm':file_vm,
                   'LFP':file_lfp,
                   'Licks':file_licks}
        
    if sounds[0] in sound_idx['GoNoGo']:
        sweep_type = 'GoNoGo'
        # Call the new definition
        gostate_filtered = align_gostate_behavior(
            folders=folders,
            file_sound=file_sound,
            csvname = 'GoTone_StateTransitions.csv',
            sample_rate=sample_rate,
            sounds=sounds,
            cam0_corrected_time=cam0_corrected_time,
            cam1_corrected_time=cam1_corrected_time
        )
        

    elif sounds[0] in sound_idx['Whitenoise']:
        sweep_type = 'Whitenoise'
        gostate_filtered = align_gostate_behavior(
            folders=folders,
            file_sound=file_sound,
            csvname = 'StateTransitions.csv',
            sample_rate=sample_rate,
            sounds=sounds,
            cam0_corrected_time=cam0_corrected_time,
            cam1_corrected_time=cam1_corrected_time
        )

    elif sounds[0] in sound_idx['Chords']:
        sweep_type = 'Chords'
        gostate_filtered = align_gostate_behavior(
            folders=folders,
            file_sound=file_sound,
            csvname = 'StateTransitions.csv',
            sample_rate=sample_rate,
            sounds=sounds,
            cam0_corrected_time=cam0_corrected_time,
            cam1_corrected_time=cam1_corrected_time
        )
    user_ans,start_ans, end_ans = Behavior_ephys_preview(
        ws_data, sample_rate, gostate_filtered, sweep_type,
        cell_id=cell, lfp_region_default=lfp_region_default,
        lfp_region_cached=lfp_region_by_cell.get(cell))
    trimmed_time = [start_ans, end_ans]
    if user_ans == 'NO':
        keep_ans = input("Remove other sweeps of this cell from the dataset? (YES/NO): ").strip().upper()
        ans.append(n_index[i])
        keep.append(keep_ans)
        continue
    if user_ans == 'YES':
        # --- NEW: Ask whether to keep LFP data ---
        while True:
            lfp_ans = input("Keep LFP data for this sweep? (YES/NO): ").strip().upper()
            if lfp_ans in ['YES', 'NO']:
                if lfp_ans == 'NO':
                    file_lfp = None  # Overwrite with None so it saves as empty
                    print("LFP data will be excluded.")
                break
            else:
                print("Invalid input. Please type YES or NO.")
        if lfp_ans == 'YES':
            if cell not in lfp_region_by_cell:
                _set_lfp_region_for_cell(
                    cell, _prompt_brain_region(
                        f"Cell {cell}: LFP brain region", lfp_region_default))
            lfp_region = lfp_region_by_cell[cell]
        else:
            lfp_region = None
        # -----------------------------------------

        gostate = {'Bonsai_StateTransitions':gostate_filtered.to_dict('list')}
        sweep_counter = 1 # Safety net: default sweep counter to 1 just in case!
    
        for j, c in enumerate(dataset['Cell_counter']):
            if c == cell:
                sweep_counter = dataset['Sweep_counter'][j] + 1
        if len(c_type_id) > c_index[i]:
            celltype = c_type_id[c_index[i]]
        else:
            celltype = None
        mouse_info = {
            'Mouse_ID': m_name,
            'Mouse_DOB': m_DOB,
            'Mouse_Strain': m_strain,
            'Mouse_Genotype': m_genotype,
            'Mouse_sex': m_sex,
            'Group': group,
            'Date': date,
            'Brain_Region': make_brain_region_pair(
                whole_region_by_cell[cell], lfp_region),
            'Brain_Region_Schema': BRAIN_REGION_PAIR_SCHEMA,
            'Cell_counter': cell,
            'Cell_type':celltype,
            'Treatment': treatment,
            'Administration': admin,
            'Dose': dose,
            'Sweep_type': sweep_type
            }
        meta_files = {
            'Mouse_ID': mouse_info.get('Mouse_ID'),
            'Mouse_DOB': mouse_info.get('Mouse_DOB'),
            'Mouse_Strain': mouse_info.get('Mouse_Strain'),
            'Mouse_Genotype': mouse_info.get('Mouse_Genotype'),
            'Mouse_sex': mouse_info.get('Mouse_sex'),
            'Group': mouse_info.get('Group'),
            'Date': mouse_info.get('Date'),
            'Brain_Region': mouse_info.get('Brain_Region'),
            'Brain_Region_Schema': mouse_info.get('Brain_Region_Schema'),
            'Cell_counter': mouse_info.get('Cell_counter'),
            'Cell_type':mouse_info.get('Cell_type'),
            'Treatment': mouse_info.get('Treatment'),
            'Administration':mouse_info.get('Administration'),
            'Dose': mouse_info.get('Dose'),
            'Sweep_type': mouse_info.get('Sweep_type'),
            'Sweep_counter': sweep_counter,
            'Sweep_ws_sampling_rate': sample_rate,
            'Sweep_ws_Vm': file_vm,
            'Sweep_ws_LFP': file_lfp,
            'Sweep_ws_licks': file_licks,
            'Bonsai_StateTransitions': gostate,
            'Trimmed_time':trimmed_time,
            'Video_name': videos
        }
                                    
        # Append to the main dataset, filling with None if the column is missing
        for key in dataset.keys():
            if key in meta_files:
                dataset[key].append(meta_files[key])
            else:
                dataset[key].append(None)
    else:
        print(f'{m_name}_{cell}_{c_type_id[c_index[i]]}_{sweep_type} is not saved.')
#%% Remove cell that was not saved
# 1. Convert your blacklist to strings just to be safe
blacklist = [str(bad_id) for i, bad_id in enumerate(ans)
             if keep[i] == 'YES']

# 2. Figure out exactly which row indices are safe to keep
# We look only at the 'Cell_counter' list
indices_to_keep = [
    i for i, cell_id in enumerate(dataset['Cell_counter']) 
    if str(cell_id) not in blacklist
]

# 3. Update EVERY list in the dataset to only keep those safe rows
for key in dataset:
    # This rebuilds the list, keeping only the data at the safe indices
    dataset[key] = [dataset[key][i] for i in indices_to_keep]

print(f"🧹 Cleanup complete! Remaining cells: {set(dataset['Cell_counter'])}")

#%%
# --- 2. Saving to .h5 ---
print('Select the Path to Save the Hierarchical Data.')
pathtosaveh5 = QFileDialog.getExistingDirectory(None, "Select Directory", r"\\research-cifs.nyumc.org\Research\sippylab\sippyt01labspace\Individual Folders\Mao-Ting\Go_NoGo\Metadata")
app.quit()
h5_filename = os.path.join(pathtosaveh5,f'{m_name}.h5')
with h5py.File(h5_filename, 'w') as hf:
    string_dtype = h5py.string_dtype(encoding='utf-8')
    
    for key, value_list in dataset.items():
        
        if len(value_list) == 0:
            print(f"Skipping '{key}' (List is empty)")
            continue
            
        # ==========================================
        # ADDED: THE "STRING SHREDDER" FIX 
        # ==========================================
        # Unpack accidentally nested strings so they don't get shredded into characters
        cleaned_list = []
        for item in value_list:
            # If it's a list or array of exactly length 1, and inside is a string...
            if isinstance(item, (list, np.ndarray)) and len(item) == 1 and isinstance(item[0], str):
                cleaned_list.append(item[0]) # Extract it! (Turns ['Word'] into 'Word')
            else:
                cleaned_list.append(item)
                
        # Overwrite the dirty list with our clean one
        value_list = cleaned_list
        # ==========================================
            
        # --- Find the first real value, ignoring 'None' placeholders ---
        first_valid = next((item for item in value_list if item is not None), None)
        
        # If the entire column is just 'None', skip saving it
        if first_valid is None:
            print(f"Skipping '{key}' (Column contains only None placeholders)")
            continue
            
        # ==========================================
        # SCENARIO 1: A flat list of strings
        # ==========================================
        if isinstance(first_valid, str):
            clean_string_list = [str(x) if x is not None else "" for x in value_list]
            hf.create_dataset(key, data=np.array(clean_string_list, dtype=object), dtype=string_dtype)
            
        # SCENARIO 2: A list of lists/arrays
        elif isinstance(first_valid, (list, np.ndarray)):
            
            valid_items = [x for x in value_list if x is not None]
            
            # --- THE FIX: Let NumPy test for true deep uniformity ---
            try:
                # Attempt to build the array. If the inner dimensions don't match, 
                # NumPy will immediately throw a ValueError.
                test_arr = np.array(valid_items)
                
                # Sometimes NumPy "succeeds" but just creates a 1D array of list objects. 
                # If it does that, it's still a ragged array.
                if test_arr.dtype == object and len(test_arr.shape) == 1:
                    is_uniform = False
                else:
                    is_uniform = True
            except ValueError:
                is_uniform = False
            
            if is_uniform:
                # UNIFORM 2D/3D ARRAY
                target_shape = test_arr.shape[1:] # Get the exact shape of a single row
                
                clean_uniform = []
                for x in value_list:
                    if x is not None:
                        clean_uniform.append(x)
                    else:
                        # Build a perfect NaN filler of the exact dimensions needed
                        empty_filler = np.full(target_shape, np.nan)
                        clean_uniform.append(empty_filler)
                        
                arr = np.array(clean_uniform)
                
                if arr.dtype.kind in ('U', 'S', 'O'):
                    # Clean uniform strings
                    clean_str_uniform = [[str(val) if val is not None else "" for val in row] for row in clean_uniform]
                    hf.create_dataset(key, data=np.array(clean_str_uniform, dtype=object), dtype=string_dtype)
                else:
                    hf.create_dataset(key, data=arr)
                    
            else:
                # RAGGED ARRAY (Different length sweeps or nested lists)
                print(f"Converting ragged array '{key}' into an HDF5 Group.")
                group = hf.create_group(key)
                
                for i, sweep_data in enumerate(value_list):
                    if sweep_data is None:
                        group.create_dataset(f"sweep_{i:03d}", data=np.array([np.nan], dtype=float))
                        continue
                        
                    try:
                        has_strings = any(isinstance(x, str) for x in sweep_data if x is not None)
                        
                        if has_strings:
                            clean_sweep = [str(x) if x is not None else "" for x in sweep_data]
                            group.create_dataset(f"sweep_{i:03d}", data=np.array(clean_sweep, dtype=object), dtype=string_dtype)
                        else:
                            clean_sweep = [x if x is not None else np.nan for x in sweep_data]
                            group.create_dataset(f"sweep_{i:03d}", data=np.array(clean_sweep, dtype=float))
                            
                    except ValueError:
                        # DOUBLE RAGGED (e.g., Bonsai Data or Camera timestamps)
                        sweep_group = group.create_group(f"sweep_{i:03d}")
                        
                        for j, sub_data in enumerate(sweep_data):
                            if sub_data is None:
                                sweep_group.create_dataset(f"item_{j}", data=np.array([np.nan], dtype=float))
                                continue
                                
                            # Convert scalar numbers hiding in arrays to proper sequences so len() works
                            if np.isscalar(sub_data):
                                sub_data = [sub_data]

                            has_sub_strings = any(isinstance(x, str) for x in sub_data if x is not None)
                            
                            if has_sub_strings:
                                clean_sub = [str(x) if x is not None else "" for x in sub_data]
                                sweep_group.create_dataset(f"item_{j}", data=np.array(clean_sub, dtype=object), dtype=string_dtype)
                            else:
                                clean_sub = [x if x is not None else np.nan for x in sub_data]
                                sweep_group.create_dataset(f"item_{j}", data=np.array(clean_sub, dtype=float))                                
        # SCENARIO 3: A list containing dictionaries (Nested Metadata & Arrays)
        elif any(isinstance(x, dict) for x in value_list):
            print(f"Creating nested groups for dictionary data in '{key}'...")
            dict_group = hf.create_group(key)
            
            # Helper function to recursively save nested dictionaries
            def save_dict_to_hdf5(hf_obj, d):
                for k, v in d.items():
                    k_str = str(k) # HDF5 keys must be strings
                    if isinstance(v, dict):
                        subgroup = hf_obj.create_group(k_str)
                        save_dict_to_hdf5(subgroup, v)
                    elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], np.ndarray):
                        # Handle lists of numpy arrays (like AP_waveform_data_mV)
                        try:
                            # Try stacking them into a single 2D array for cleaner storage
                            hf_obj.create_dataset(k_str, data=np.vstack(v))
                        except ValueError:
                            # If arrays are different lengths, save them individually in a subgroup
                            arr_group = hf_obj.create_group(k_str)
                            for j, arr in enumerate(v):
                                arr_group.create_dataset(f"trace_{j}", data=arr)
                    elif v is not None:
                        # Handle standard scalars, numbers, and strings
                        try:
                            hf_obj.create_dataset(k_str, data=v)
                        except TypeError:
                            # Fallback for completely unrecognizable types
                            hf_obj.create_dataset(k_str, data=str(v))

            # Loop through the value_list (e.g., your sweeps)
            for i, item in enumerate(value_list):
                if item is None:
                    continue # Skip empty sweeps
                
                # Create a subgroup for this specific sweep index
                sweep_group = dict_group.create_group(f"Sweep_{i}")
                save_dict_to_hdf5(sweep_group, item)
        # SCENARIO 3.5: A Pandas DataFrame (e.g., gostate_filtered)
        elif isinstance(value_list, pd.DataFrame):
            print(f"Saving DataFrame '{key}' natively column-by-column...")
            
            # Create a group to hold all the columns
            df_group = hf.create_group(key)
            
            # Loop through each column in the dataframe
            for col_name in value_list.columns:
                col_data = value_list[col_name]
                
                # Check if the column contains Text/Strings (pandas calls this 'object' type)
                if col_data.dtype == 'O':
                    # Replace NaNs with empty strings and convert to HDF5 byte-strings ('S')
                    clean_strings = col_data.fillna("").astype(str).tolist()
                    df_group.create_dataset(col_name, data=np.array(clean_strings, dtype='S'))
                
                # If it's Floats or Integers, save it directly in its native format!
                else:
                    df_group.create_dataset(col_name, data=col_data.to_numpy())
        # SCENARIO 4: A flat list of numbers OR strings
        else:
            try:
                # First, attempt to save it as a numeric (float) array
                clean_numbers = [x if x is not None else np.nan for x in value_list]
                hf.create_dataset(key, data=np.array(clean_numbers, dtype=float))
                
            except (TypeError, ValueError):
                # If it fails (like hitting the string 'ITI'), save it as a text array instead
                print(f"⚠️ '{key}' contains text labels. Saving as string array...")
                
                # Convert everything to a string, replacing missing data with an empty string
                clean_strings = [str(x) if x is not None else "" for x in value_list]
                
                # 'S' tells HDF5 to store this as a byte-string array, which it requires for text
                hf.create_dataset(key, data=np.array(clean_strings, dtype='S'))


print(f"\nSuccessfully saved dataset to {h5_filename}")
globals().clear()

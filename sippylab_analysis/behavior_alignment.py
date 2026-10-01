# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""Behavior: Bonsai parsing/alignment, trial & whitenoise epochs, lick alignment."""
import os
import numpy as np
import pandas as pd

from .io_utils import normalize_bonsai_dataframe
from .ephys_processing import (remove_aps_and_interpolate,
                               datasortedbytime, datasortedbytime_v2)


def Datanormalizer(data_dict, timerange, ws_fs, cell_type):
    baseline = timerange[0] * -1 if timerange[0] < 0 else 0
    df = {}
    for b_group in data_dict:
        sub = {}
        for r_group in data_dict[b_group]:
            data = data_dict[b_group][r_group]
            if r_group != 'lick':
                
                # FIXED: Now checks if data is empty OR if the first trial is empty
                if not data or len(data[0]) == 0:
                    if r_group not in sub:
                        sub[r_group] = []
                        
                else:
                    time = np.arange(len(data[0])) / ws_fs - baseline
                    data_normalized = []
                    time_index = np.where((time >= timerange[0]) & (time <= (timerange[1]+1/ws_fs)))[0]
                    time_base_index = np.where((time >= -0.2) & (time <= (0+1/ws_fs)))[0]
                    
                    for i in range(len(data)):
                        # FIXED: Convert to NumPy array first so we can safely index it!
                        trial_data = np.array(data[i]) 
                        
                        base_mean = np.mean(trial_data[time_base_index])
                        traces = trial_data[time_index] - base_mean
                        
                        v_cleaned, peaks, thresh_idx, trough_idx = remove_aps_and_interpolate(
                            v_data=traces, 
                            sampling_rate=ws_fs, 
                            cell_type=cell_type
                        )
                        data_normalized.append(v_cleaned)
                        
                    if r_group not in sub:
                        sub[r_group] = data_normalized
            else:
                continue
                
        if b_group not in df:
            df[b_group]=sub
            
    return df

# Audit alias
normalize_epoch_data = Datanormalizer


def process_behavior_and_ephys(chara_data, cell, sampling_rate, time_to_skip=0, show_plot=False, datasortedbytime=None):
    """
    Extracts, aligns, and clips electrophysiology, behavior (Bonsai), and camera data for a specific cell.
    """
    # Helper to grab the specific cell's data cleanly
    cell_row = chara_data.loc[chara_data['Cell_counter'] == cell]
    
    # Extract Wavesurfer arrays
    patch = cell_row['Sweep_ws_Vm'].iloc[0]
    lfp = cell_row['Sweep_ws_LFP'].iloc[0]
    sound_pulse = cell_row['Sweep_ws_Sound'].iloc[0]
    lick = cell_row['Sweeep_ws_licks'].iloc[0]
    time = np.arange(len(patch)) / sampling_rate + time_to_skip
    
    # Optional Plotting
    if show_plot:
        plt.rcParams['svg.fonttype'] = 'none'
        plt.rcParams["figure.figsize"] = (10, 5)
        fig, ax = plt.subplots(2, 2)
        ax[0,0].plot(time, patch) 
        ax[0,0].set(ylabel='Vm (mV)')
        ax[0,1].plot(time, lfp)
        ax[0,1].set(ylabel='LFP (µV)')
        ax[1,0].plot(time, sound_pulse)
        ax[1,0].set(ylabel='Sound pulses (V)')
        ax[1,1].plot(time, lick)
        ax[1,1].set(ylabel='licks (V)')
        plt.tight_layout()
        plt.show()
        
        # Read, decode, and normalize Bonsai data from either pipeline version
    gostate = cell_row['Bonsai_StateTransitions'].iloc[0]
    gostate_pd = normalize_bonsai_dataframe(gostate)
    
    # Ensure byte-strings are decoded safely
    if 'state_id' in gostate_pd.columns:
        gostate_pd['state_id'] = gostate_pd['state_id'].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else str(x))
        
    # sound_bonsai = cell_row['Bonsai_sounds'].iloc[0] # Extracted but currently unused
    
    # Calculate Hit and False rate
    # Calculate Hit and False rate
    hitnum = (gostate_pd['state_id'] == 'Hit').sum()
    missnum = (gostate_pd['state_id'] == 'Miss').sum()
    hitrate = (hitnum * 100) / (hitnum + missnum) if (hitnum + missnum) > 0 else np.nan

    if gostate_pd['state_id'].str.contains('NoGo').any():
        correctnum = (gostate_pd['state_id'] == 'CorrectRejection').sum()
        falsenum = (gostate_pd['state_id'] == 'FalseAlarm').sum()
        falserate = (falsenum * 100) / (falsenum + correctnum) if (falsenum + correctnum) > 0 else np.nan
    else:
        falserate = np.nan

    # Filter out non-trial state rows. `Lick` is written at every detected lick
    # by the newer Python acquisition (maotinghsu/gonogo_task) and must be
    # dropped before the trial-grouping logic below. `ITIProlonged` is kept for
    # older Bonsai data (the new acquisition no longer emits it).
    _drop = {'ManualReward', 'ITIProlonged', 'Lick'}
    mask = ~gostate_pd['state_id'].isin(_drop)
    gostate_filtered = gostate_pd[mask].dropna().reset_index(drop=True)
    
    gonogo_df = gostate_filtered.loc[gostate_filtered['state_id'].isin(['Go', 'NoGo', 'CatchGo'])].reset_index(drop=True)
    
    start_time = gonogo_df.iloc[0]['elapsed_time_s']
    start_trial = gonogo_df.iloc[0]['trial']
    end_time = gonogo_df.iloc[-1]['elapsed_time_s']
    end_trial = gonogo_df.iloc[-1]['trial']
    
    end_state = gostate_filtered.loc[gostate_filtered['trial'] == end_trial]
    pulse_width = 0.1 # sec
    
    # Find start and end pulse of wavesurfer
    high_indices = np.where(sound_pulse >= 3)[0]
    start_point, end_point = 0, len(patch) # Defaults
    
    if len(high_indices) > 0:
        jumps = np.where(np.diff(high_indices) > 1)[0] 
        pulse_starts = [high_indices[0]] + [high_indices[j + 1] for j in jumps]
        
        start_point = pulse_starts[0]
        if end_state.iloc[-1]['Id'] in ['Miss', 'CorrectRejection', 'CatchHit', 'CatchMiss']:
            end_point = pulse_starts[-1]
        else:
            thres = 1.01
            if (jumps[-1] - pulse_starts[-1]) > (sampling_rate * pulse_width * thres):
                end_point = pulse_starts[-1]
            else:
                end_point = pulse_starts[-2] if len(pulse_starts) > 1 else pulse_starts[-1]

    pre = 2 # sec
    post = 3 # sec

    # Clip data based on calculated points
    clip_start = max(0, start_point - int(pre * sampling_rate))
    clip_end = min(len(patch), end_point + 1 + int(post * sampling_rate))
    
    patch_clip = patch[clip_start:clip_end]
    lfp_clip = lfp[clip_start:clip_end]
    sound_pulse_clip = sound_pulse[clip_start:clip_end]
    lick_clip = lick[clip_start:clip_end]
    
    adjusted_fs = (end_point - start_point) / (end_time - start_time) 
    time_clip = np.arange(len(patch_clip)) / adjusted_fs + (start_time - pre)

    # Filter trials in range
    triallist = range(start_trial, end_trial + 1, 1)
    gostateinrange = gostate_filtered.loc[gostate_filtered['Trial'].isin(triallist)].reset_index(drop=True)

    # Insert WaveSurfer indices into DataFrame
    times = gostateinrange['ElapsedTime'].values
    if datasortedbytime is not None:
        timearray = [np.array(time_clip)]
        indices = datasortedbytime(timearray=timearray, valuetoinsert=[times], 
                                   #df=gostateinrange
                                   )
        for i, head in enumerate(['ws_index']):
            gostateinrange[head] = indices[i]

    # Camera alignment
    cam_timestamps = cell_row['Camera_timestamp'].iloc[0]
    cam_harp_timestamps = cell_row['Camera_harp_timestamp'].iloc[0]
    
    cam0, cam1 = cam_timestamps[0], cam_timestamps[1]
    cam0_time, cam1_time = cam_harp_timestamps[0], cam_harp_timestamps[1]

    # Correct camera times
    cam0_diff = cam0_time[0] - cam0[0] / 1000000000 
    cam0_corrected_time = (cam0 / 1000000000) + cam0_diff
    
    cam1_diff = cam1_time[0] - cam1[0] / 1000000000 
    cam1_corrected_time = (cam1 / 1000000000) + cam1_diff

    # Add camera indices using fast numpy search
    idx_0 = np.searchsorted(cam0_corrected_time, times, side='right') - 1
    gostateinrange['cam0_index'] = np.clip(idx_0, 0, len(cam0_corrected_time) - 2)

    idx_1 = np.searchsorted(cam1_corrected_time, times, side='right') - 1
    gostateinrange['cam1_index'] = np.clip(idx_1, 0, len(cam1_corrected_time) - 2)
    
    # Bundle all processed data to return
    processed_data = {
        'hitrate': hitrate,
        'falserate': falserate,
        'patch_clip': patch_clip,
        'lfp_clip': lfp_clip,
        'sound_pulse_clip': sound_pulse_clip,
        'lick_clip': lick_clip,
        'time_clip': time_clip,
        'gostateinrange': gostateinrange,
    }
    
    return processed_data


def extract_trial_epochs(ws_data, timeframe, result_dict, sampling_rate, baseline=0.2, record=0.3):
    """
    Slices the continuous electrophysiology and lick data into trial-based epochs
    based on the behavioral outcome.
    """
    ws_start_frame = int(timeframe[0]*sampling_rate)
    ws_end_frame = int(timeframe[1]*sampling_rate+1)
    
    try:
        ws_data['LFP']
    except KeyError:
        patch_clip = ws_data['Vm'][ws_start_frame:ws_end_frame]
        lick_clip = ws_data['Licks'][ws_start_frame:ws_end_frame]
    else:
        patch_clip = ws_data['Vm'][ws_start_frame:ws_end_frame]
        lfp_clip = ws_data['LFP'][ws_start_frame:ws_end_frame]
        lick_clip = ws_data['Licks'][ws_start_frame:ws_end_frame]
    
    gohit_vm, gohit_lfp, gohit_lick = [], [], []
    gomiss_vm, gomiss_lfp, gomiss_lick = [], [], []
    nogofail_vm, nogofail_lfp, nogofail_lick = [], [], []
    nogocorrect_vm, nogocorrect_lfp, nogocorrect_lick = [], [], []
    catchhit_vm, catchhit_lfp, catchhit_lick = [], [], []
    catchmiss_vm, catchmiss_lfp, catchmiss_lick = [], [], []
    
    # ===================================================================
    # FIX 1: filter out the Joystick rows (and any other non-trial states)
    # BEFORE we trim and group. This is the root cause of the bug: when
    # Joystick rows are interleaved with trial states, iloc[1] and iloc[2]
    # don't land on the stimulus/outcome rows - they land on Joystick rows,
    # which silently breaks Hit/Timeout/CatchHit extraction.
    # ===================================================================
    TRIAL_STATES = {
        'ITI', 'Go', 'NoGo', 'CatchGo', 'CatchNoGo',
        'Hit', 'Miss', 'Timeout', 'FalseAlarm',
        'CorrectRejection', 'CatchHit', 'CatchMiss',
    }
    result_dict = result_dict.loc[
        result_dict['state_id'].isin(TRIAL_STATES)
    ].reset_index(drop=True)
    
    # NaN-fill Wavesurfer column as before
    x_full = result_dict['Wavesurfer'].to_numpy().copy()
    x_valid = result_dict['elapsed_time_s'].to_numpy().copy()
    nan_mask = np.isnan(x_full)
    if nan_mask.any():
        x_full[nan_mask] = np.interp(
            x_valid[nan_mask],
            x_valid[~nan_mask],
            x_full[~nan_mask]
        )
    x_full = [int(i) for i in x_full]
    result_dict['Wavesurfer'] = x_full
    
    bon_trim = result_dict.loc[
        (result_dict['Wavesurfer'] > ws_start_frame) &
        (result_dict['Wavesurfer'] < ws_end_frame)
    ].reset_index(drop=True)
    grouped = bon_trim.groupby('trial')

    # ===================================================================
    # FIX 2: instead of relying on positional indexing (iloc[1], iloc[2])
    # which silently breaks if a trial happens to have an unexpected
    # number of rows, find the stimulus row and the outcome row by NAME.
    # This is robust to row count and ordering.
    # ===================================================================
    STIMULUS_STATES = {'Go', 'NoGo', 'CatchGo', 'CatchNoGo'}
    OUTCOME_STATES = {'Hit', 'Miss', 'Timeout', 'FalseAlarm',
                      'CorrectRejection', 'CatchHit', 'CatchMiss'}

    for trial_id, trialdata in grouped:
        # Find the stimulus row (ws_index lives here)
        stim_rows = trialdata[trialdata['state_id'].isin(STIMULUS_STATES)]
        if stim_rows.empty:
            continue
        ws_index = stim_rows.iloc[0]['Wavesurfer']

        # Find the outcome row (last classification of the trial)
        outcome_rows = trialdata[trialdata['state_id'].isin(OUTCOME_STATES)]
        if outcome_rows.empty:
            continue
        outcome = outcome_rows.iloc[-1]['state_id']

        # Pre-calculate slice window
        start = int(ws_index - (baseline * sampling_rate))
        end = int(ws_index + (record * sampling_rate) + 1)
        
        if start < 0 or end > len(patch_clip):
            continue
            
        mapping = {
            'Hit': (gohit_vm, gohit_lfp, gohit_lick),
            'Miss': (gomiss_vm, gomiss_lfp, gomiss_lick),
            'Timeout': (nogofail_vm, nogofail_lfp, nogofail_lick),
            'FalseAlarm': (nogofail_vm, nogofail_lfp, nogofail_lick),  # FA == Timeout in this map
            'CorrectRejection': (nogocorrect_vm, nogocorrect_lfp, nogocorrect_lick),
            'CatchHit': (catchhit_vm, catchhit_lfp, catchhit_lick),
            'CatchMiss': (catchmiss_vm, catchmiss_lfp, catchmiss_lick),
        }

        if outcome in mapping:
            vm_list, lfp_list, lick_list = mapping[outcome]
            vm_list.append(patch_clip[start:end])
            lick_list.append(lick_clip[start:end])
            try:
                lfp_clip
            except NameError:
                lfp_list.append([])
            else:
                lfp_list.append(lfp_clip[start:end])

    return {
        'Hit': {'vm': gohit_vm, 'lfp': gohit_lfp, 'lick': gohit_lick},
        'Miss': {'vm': gomiss_vm, 'lfp': gomiss_lfp, 'lick': gomiss_lick},
        'Timeout': {'vm': nogofail_vm, 'lfp': nogofail_lfp, 'lick': nogofail_lick},
        'CorrectRejection': {'vm': nogocorrect_vm, 'lfp': nogocorrect_lfp, 'lick': nogocorrect_lick},
        'CatchHit': {'vm': catchhit_vm, 'lfp': catchhit_lfp, 'lick': catchhit_lick},
        'CatchMiss': {'vm': catchmiss_vm, 'lfp': catchmiss_lfp, 'lick': catchmiss_lick},
    }


def extract_whitenoise_epochs(ws_data, timeframe, result_dict, sampling_rate, baseline=0.2, record=0.3):
    """
    Slices electrophysiology data for passive Whitenoise sweeps, 
    categorizing trials strictly by Decibel level (Sound ID).
    """
    ws_start_frame = int(timeframe[0]*sampling_rate)
    ws_end_frame = int(timeframe[1]*sampling_rate+1)
    
    # Map your Sound IDs to readable Decibel labels
    db_map = {15: '80dB', 16: '70dB', 17: '60dB', 18: '50dB'}

    # Initialize storage dictionary
    epochs = {
        '80dB': {'vm': [], 'lfp': []},
        '70dB': {'vm': [], 'lfp': []},
        '60dB': {'vm': [], 'lfp': []},
        '50dB': {'vm': [], 'lfp': []}
    }
    
    # Safely slice the data within the trimmed timeframe
    vm_clip = ws_data['Vm'][ws_start_frame:ws_end_frame]
    has_lfp = 'LFP' in ws_data
    if has_lfp:
        lfp_clip = ws_data['LFP'][ws_start_frame:ws_end_frame]
        
    # Handle old vs new column headers
    if 'elapsed_time_s' in result_dict.columns:
        x_valid = result_dict['elapsed_time_s'].to_numpy().copy()
        trial_col = 'trial'
    else:
        x_valid = result_dict['ElapsedTime'].to_numpy().copy()
        trial_col = 'Trial'

    # Trim and clean Bonsai data
    x_full = result_dict['Wavesurfer'].to_numpy().copy()
    
    nan_mask = np.isnan(x_full)
    if nan_mask.any():
        x_full[nan_mask] = np.interp(x_valid[nan_mask], x_valid[~nan_mask], x_full[~nan_mask])
        
    result_dict['Wavesurfer'] = [int(i) for i in x_full]
    
    bon_trim = result_dict.loc[(result_dict['Wavesurfer'] > ws_start_frame) & (result_dict['Wavesurfer'] < ws_end_frame)].reset_index(drop=True)
    grouped = bon_trim.groupby(trial_col)

    for trial_id, trialdata in grouped:
        # For passive sweeps, we usually only need the "Tone" state row
        if len(trialdata) < 1:
            continue
            
        # Find the row where the tone is actually delivered
        # (Depending on your Bonsai script, this might be 'Tone', 'Stimulus', or just index 1)
        # Here we assume the Sound ID is attached to the main state transition
        sound_id = trialdata.iloc[-1]['Sound']
        ws_index = trialdata.iloc[-1]['Wavesurfer']
        
        if pd.isna(sound_id) or int(sound_id) not in db_map:
            continue
            
        db_label = db_map[int(sound_id)]
        
        # Slice boundaries
        start = int(ws_index - (baseline * sampling_rate))
        end = int(ws_index + (record * sampling_rate) + 1)
        
        if start < 0 or end > len(vm_clip):
            continue
            
        epochs[db_label]['vm'].append(vm_clip[start:end])
        if has_lfp:
            epochs[db_label]['lfp'].append(lfp_clip[start:end])

    return epochs


def extract_passive_epochs(ws_data, timeframe, result_dict, sampling_rate,
                           sound_id_label_map, baseline=0.2, record=0.3):
    """Slice Vm/LFP around each passive-sweep stimulus, keyed by Sound ID.

    Generic version of :func:`extract_whitenoise_epochs`: instead of the fixed dB
    map it takes ``sound_id_label_map`` ({int Sound ID -> category label}), so it
    serves BOTH Whitenoise (dB levels) and Chords (frequency bands) — pass
    ``config.DB_MAP`` or ``config.CHORD_MAP`` respectively. Categorization,
    timeframe trimming, Wavesurfer-gap interpolation and slice boundaries are
    identical to the whitenoise extractor (logic preserved verbatim); only the
    label lookup is parameterized. Returns ``{label: {'vm': [...], 'lfp': [...]}}``
    with one entry per label in ``sound_id_label_map``.
    """
    ws_start_frame = int(timeframe[0]*sampling_rate)
    ws_end_frame = int(timeframe[1]*sampling_rate+1)

    # One bucket per stimulus category (preserve map insertion order for panels).
    epochs = {label: {'vm': [], 'lfp': []}
              for label in dict.fromkeys(sound_id_label_map.values())}

    # Safely slice the data within the trimmed timeframe
    vm_clip = ws_data['Vm'][ws_start_frame:ws_end_frame]
    has_lfp = 'LFP' in ws_data
    if has_lfp:
        lfp_clip = ws_data['LFP'][ws_start_frame:ws_end_frame]

    # Handle old vs new column headers
    if 'elapsed_time_s' in result_dict.columns:
        x_valid = result_dict['elapsed_time_s'].to_numpy().copy()
        trial_col = 'trial'
    else:
        x_valid = result_dict['ElapsedTime'].to_numpy().copy()
        trial_col = 'Trial'

    # Trim and clean Bonsai data
    x_full = result_dict['Wavesurfer'].to_numpy().copy()

    nan_mask = np.isnan(x_full)
    if nan_mask.any():
        x_full[nan_mask] = np.interp(x_valid[nan_mask], x_valid[~nan_mask], x_full[~nan_mask])

    result_dict['Wavesurfer'] = [int(i) for i in x_full]

    bon_trim = result_dict.loc[(result_dict['Wavesurfer'] > ws_start_frame) & (result_dict['Wavesurfer'] < ws_end_frame)].reset_index(drop=True)
    grouped = bon_trim.groupby(trial_col)

    for trial_id, trialdata in grouped:
        if len(trialdata) < 1:
            continue

        sound_id = trialdata.iloc[-1]['Sound']
        ws_index = trialdata.iloc[-1]['Wavesurfer']

        if pd.isna(sound_id) or int(sound_id) not in sound_id_label_map:
            continue

        label = sound_id_label_map[int(sound_id)]

        # Slice boundaries
        start = int(ws_index - (baseline * sampling_rate))
        end = int(ws_index + (record * sampling_rate) + 1)

        if start < 0 or end > len(vm_clip):
            continue

        epochs[label]['vm'].append(vm_clip[start:end])
        if has_lfp:
            epochs[label]['lfp'].append(lfp_clip[start:end])

    return epochs


def extract_chord_epochs(ws_data, timeframe, result_dict, sampling_rate,
                         chord_map=None, baseline=0.2, record=0.3):
    """Slice Vm/LFP around each passive Chords stimulus, keyed by chord band.

    Thin wrapper over :func:`extract_passive_epochs` using ``config.CHORD_MAP``
    (Sound IDs 2..9 -> eight overlapping frequency bands, Chord 1..8). Pass
    ``chord_map`` to override. Returns
    ``{chord_label: {'vm': [...], 'lfp': [...]}}``.
    """
    if chord_map is None:
        from .config import CHORD_MAP as chord_map
    return extract_passive_epochs(ws_data, timeframe, result_dict, sampling_rate,
                                  chord_map, baseline=baseline, record=record)


def align_to_first_response_lick(vm_trials, lfp_trials, lick_trials, fs, tone_baseline_sec=1.0, response_window_sec=1.0, pre_lick_sec=0.5, post_lick_sec=1.0, threshold=0.2):
    """
    Finds the first lick (> 0.2V) ONLY within the designated response window following the tone.
    Extracts a new window of data centered exactly on that specific lick.
    """
    aligned_vm = []
    aligned_lfp = []
    aligned_lick = []
    
    # Calculate slice sizes
    pre_samples = int(pre_lick_sec * fs)
    post_samples = int(post_lick_sec * fs)

    # Calculate exact array indices for the Tone and the end of the Response Window
    tone_idx = int(tone_baseline_sec * fs)
    window_end_idx = int((tone_baseline_sec + response_window_sec) * fs)

    for i in range(len(lick_trials)):
        lick_trace = lick_trials[i]
        vm_trace = vm_trials[i]
        
        has_lfp = len(lfp_trials) > 0 and len(lfp_trials[i]) > 0
        lfp_trace = lfp_trials[i] if has_lfp else []

        # ---------------------------------------------------------
        # CRITICAL FIX: Only look for licks inside the response window!
        # ---------------------------------------------------------
        valid_lick_window = lick_trace[tone_idx:window_end_idx]
        
        # Find threshold crossings within this specific window
        crossings = np.where(np.array(valid_lick_window) >= threshold)[0]

        # If a lick occurred in the valid window
        if len(crossings) > 0:
            # Map the local window index back to the true index in the full trace
            first_lick_idx = tone_idx + crossings[0]

            # Safety check: Ensure the slice won't go out of bounds
            if (first_lick_idx - pre_samples >= 0) and (first_lick_idx + post_samples < len(lick_trace)):

                aligned_vm.append(vm_trace[first_lick_idx - pre_samples : first_lick_idx + post_samples])
                aligned_lick.append(lick_trace[first_lick_idx - pre_samples : first_lick_idx + post_samples])

                if has_lfp:
                    aligned_lfp.append(lfp_trace[first_lick_idx - pre_samples : first_lick_idx + post_samples])

    return aligned_vm, aligned_lfp, aligned_lick


def align_gostate_behavior(folders, file_sound, csvname, sample_rate, sounds, cam0_corrected_time, cam1_corrected_time):
    """
    Processes GoTone state transitions, extracts WaveSurfer sound pulses, 
    and aligns behavioral timestamps to Camera 0 and Camera 1 frames.
    """
    # 1. Load and filter state transitions
    b_state = pd.read_csv(os.path.join(folders, csvname), engine='pyarrow')
    b_state = normalize_bonsai_dataframe(b_state)  # <-- unifies OLD and NEW Bonsai formats
    
    # Filter out unwanted events using the new column headers. `Lick` is written
    # at every detected lick by the newer Python acquisition
    # (maotinghsu/gonogo_task) and must be dropped too.
    unwanted_states = ['ManualReward', 'FalseAlarm', 'ITIProlonged', 'Lick']
    
    # Use pandas to keep only states NOT in the unwanted list
    df_filtered = b_state[~b_state['state_id'].isin(unwanted_states)]
    gostate_filtered = df_filtered.dropna(subset=['state_id']).reset_index(drop=True)

    # 2. Extract WaveSurfer pulses
    sound_pulse = np.array(file_sound)
    high_indices = np.where(sound_pulse >= 3)[0]
    
    real_start = []
    
    if len(high_indices) > 0:
        jumps = np.where(np.diff(high_indices) > 1)[0] # the end of pulse
        pulse_starts = [high_indices[0]]
        
        for j in jumps:
            pulse_starts.append(high_indices[j + 1]) # start of the pulse
            
        real_start = pulse_starts
                
    # 3. Merge Sounds and WaveSurfer data into the filtered states
    s_merged = []
    p_merged = []
    id_idx = 0
    
    # Updated valid IDs (CatchTrial -> CatchGo)
    valid_ids = {'Go', 'NoGo', 'CatchGo', 'Hit', 'Timeout', 'Tone'}
    
    for state in gostate_filtered['state_id']:
        if state in valid_ids:
            # Safety check to prevent index out of bounds
            if id_idx < len(sounds):
                s_merged.append(sounds[id_idx])
                p_merged.append(real_start[id_idx] if id_idx < len(real_start) else np.nan)
                id_idx += 1
            else:
                s_merged.append(np.nan)
                p_merged.append(np.nan)
        else:
            s_merged.append(np.nan)
            p_merged.append(np.nan)
            
    gostate_filtered['Sound'] = s_merged
    gostate_filtered['Wavesurfer'] = p_merged
    
    # 4. Map elapsed_time_s to Camera Indices
    times = gostate_filtered['elapsed_time_s'].values
    timearray = [np.array(cam0_corrected_time), np.array(cam1_corrected_time)]
    
    indices = datasortedbytime_v2(timearray=timearray, valuetoinsert=times)
    
    head = ['cam0_index', 'cam1_index']
    for i in range(len(indices)):
        gostate_filtered[head[i]] = indices[i]
        
    return gostate_filtered

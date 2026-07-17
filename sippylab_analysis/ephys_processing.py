# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""Ephys: AP detection/removal, intrinsic properties, WaveSurfer sweeps.

NOTE: two AP-removal variants are kept on purpose -
  remove_aps_and_interpolate          -> cell_type / dV/dt version (used by behavior normalization & plotting)
  remove_aps_and_interpolate_legacy   -> peak_height version (used by Intrinsic_property_analyzer; preserves your validated intrinsic results)
Likewise datasortedbytime (flat) vs datasortedbytime_v2 (list-of-arrays) are both kept.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, peak_widths, savgol_filter

from .config import (CHAR_BASE_PERIOD, CHAR_INJECT_PERIOD, CHAR_POST_PERIOD,
                     CHAR_CURRENT_STEP, VM_GAIN, LFP_GAIN)


def remove_aps_and_interpolate(v_data, sampling_rate=20000, cell_type=''):
    """
    Finds action potentials using dV/dt, applies dynamic time buffers to capture 
    the full base of the spike, and bridges the gap using linear interpolation.
    """
    if cell_type == 'CIN':
        dvdt_threshold=10
        pre_buffer_ms=1.5
        post_buffer_ms=2.5
    elif cell_type == 'D1' or cell_type == 'D2':
        dvdt_threshold=15
        pre_buffer_ms=0.5
        post_buffer_ms=1
    else:
        # FIXED: Add a safety fallback for 'MSN' or any undefined cell types!
        dvdt_threshold=15
        pre_buffer_ms=0.5
        post_buffer_ms=1
    dt_ms = 1000 / sampling_rate
    dvdt = np.gradient(v_data) / dt_ms
    
    # 1. Find AP Upstrokes
    min_spike_distance = int(0.002 * sampling_rate)
    upstrokes, _ = find_peaks(dvdt, height=dvdt_threshold, distance=min_spike_distance)
    
    if len(upstrokes) == 0:
        return np.copy(v_data), [], [], []
        
    # 2. Translate Upstroke to True Peak
    peaks = []
    search_peak_max = int(0.005 * sampling_rate) 
    
    for up_idx in upstrokes:
        window_end = min(len(v_data), up_idx + search_peak_max)
        if window_end > up_idx:
            true_peak_idx = up_idx + np.argmax(v_data[up_idx:window_end])
            peaks.append(true_peak_idx)
            
    peaks = np.array(peaks)
    
    # Calculate buffer sizes in samples
    pre_buffer_samples = int((pre_buffer_ms / 1000) * sampling_rate)
    post_buffer_samples = int((post_buffer_ms / 1000) * sampling_rate)
    
    valid_mask = np.ones(len(v_data), dtype=bool)
    
    search_back_max = int(0.005 * sampling_rate)
    search_fwd_max = int(0.020 * sampling_rate)
    
    threshold_indices = []
    return_indices = []
    
    # 3. Locate the bounds for each AP
    for p in peaks:
        # --- Find Threshold (Scan backward) ---
        thresh_idx = p
        for i in range(p, max(0, p - search_back_max), -1):
            if dvdt[i] < dvdt_threshold:
                thresh_idx = i
                break
                
        thresh_voltage = v_data[thresh_idx]
                
        # --- Find Return to Threshold (Scan forward) ---
        return_idx = p
        window_end = min(len(v_data), p + search_fwd_max)
        
        for i in range(p, window_end):
            if v_data[i] <= thresh_voltage:
                return_idx = i
                break
        else:
            return_idx = window_end
            
        # Apply the explicit time buffers to widen the cut!
        thresh_idx = max(0, thresh_idx - pre_buffer_samples)
        return_idx = min(len(v_data) - 1, return_idx + post_buffer_samples)
        
        threshold_indices.append(thresh_idx)
        return_indices.append(return_idx)
        
        # Mark this specific AP window as False
        valid_mask[thresh_idx:return_idx] = False

    # 4. Interpolate the missing data
    x_full = np.arange(len(v_data))
    
    x_valid = x_full[valid_mask]
    y_valid = v_data[valid_mask]
    
    v_interpolated = np.interp(x_full, x_valid, y_valid)
    
    return v_interpolated, peaks, threshold_indices, return_indices


def remove_aps_and_interpolate_legacy(v_data, sampling_rate=20000, peak_height=0, dvdt_threshold=20):
    """
    Finds action potentials, masks the data from threshold to trough, 
    and bridges the gap using linear interpolation.
    """
    # 1. Calculate the derivative (dV/dt) in mV/ms
    dt_ms = 1000 / sampling_rate
    dvdt = np.gradient(v_data) / dt_ms
    
    # 2. Find Action Potential peaks
    peaks, _ = find_peaks(v_data, height=peak_height)
    
    if len(peaks) == 0:
        print("No action potentials detected. Returning original trace.")
        return np.copy(v_data)
        
    # Create a boolean mask starting as all True (valid data)
    valid_mask = np.ones(len(v_data), dtype=bool)
    
    # Define maximum search windows to prevent infinite loops on messy traces
    search_back_max = int(0.005 * sampling_rate) # Max 5 ms before peak
    search_fwd_max = int(0.015 * sampling_rate)  # Max 15 ms after peak
    
    threshold_indices = []
    trough_indices = []
    
    # 3. Locate the bounds for each AP
    for p in peaks:
        # --- Find Threshold (Scan backward) ---
        thresh_idx = p
        # Scan backward until dV/dt drops below your threshold
        for i in range(p, max(0, p - search_back_max), -1):
            if dvdt[i] < dvdt_threshold:
                thresh_idx = i
                break
                
        # --- Find Trough (Scan forward) ---
        trough_idx = p
        window_end = min(len(v_data), p + search_fwd_max)
        
        # The trough is the absolute minimum voltage in the window immediately following the peak
        if window_end > p:
            trough_idx = p + np.argmin(v_data[p:window_end])
            
        # Add a tiny 2-sample safety buffer to completely clear the AP edges
        thresh_idx = max(0, thresh_idx - 2)
        trough_idx = min(len(v_data) - 1, trough_idx + 2)
        
        threshold_indices.append(thresh_idx)
        trough_indices.append(trough_idx)
        
        # Mark this specific AP window as False (needs to be removed)
        valid_mask[thresh_idx:trough_idx] = False

    # 4. Interpolate the missing data
    # Create an array of our x-axis indices
    x_full = np.arange(len(v_data))
    
    # Isolate only the valid x and y coordinates
    x_valid = x_full[valid_mask]
    y_valid = v_data[valid_mask]
    
    # Use numpy's linear interpolation to fill in the missing x_full coordinates
    v_interpolated = np.interp(x_full, x_valid, y_valid)
    
    return v_interpolated, peaks, threshold_indices, trough_indices


def find_ap_peaks(v_data, sampling_rate=20000, cell_type='MSN', custom_threshold=None):
    """
    Finds action potential peaks based on dV/dt (slope), automatically 
    adjusting threshold parameters based on the specific cell type.
    
    Returns:
        peaks (numpy array): The indices of the true voltage peaks.
    """
    
    # 1. Determine dV/dt threshold based on cell type
    if custom_threshold is not None:
        dvdt_thresh = custom_threshold
    elif cell_type.upper() == 'CIN':
        dvdt_thresh = 10  # CINs have slower, broader spikes
    elif cell_type.upper() == 'D1' or cell_type.upper() == 'D2':
        dvdt_thresh = 15  # MSNs have fast, sharp spikes
    else:
        print(f"Unknown cell type '{cell_type}'. Defaulting to threshold=15")
        dvdt_thresh = 15 

    # 2. Calculate the derivative (dV/dt) in mV/ms
    dt_ms = 1000 / sampling_rate
    dvdt = np.gradient(v_data) / dt_ms
    
    # 3. Find AP Upstrokes using the slope
    # distance=2ms prevents double-counting noise on the exact same upstroke
    min_spike_distance = int(0.002 * sampling_rate) 
    upstrokes, _ = find_peaks(dvdt, height=dvdt_thresh, distance=min_spike_distance)
    
    if len(upstrokes) == 0:
        return np.array([]) # Safely return an empty array if no spikes fire
        
    # 4. Translate Upstrokes to True Voltage Peaks
    peaks = []
    search_peak_max = int(0.005 * sampling_rate) # Look ahead max 5ms for the true peak
    
    for up_idx in upstrokes:
        window_end = min(len(v_data), up_idx + search_peak_max)
        if window_end > up_idx:
            # The true peak is the absolute highest voltage right after the max slope
            true_peak_idx = up_idx + np.argmax(v_data[up_idx:window_end])
            peaks.append(true_peak_idx)
            
    return np.array(peaks)


def datasortedbytime(timearray, valuetoinsert):
    for i in timearray:
        bins = np.array(i)
        # Perform binary search across the massive time_clip array
        indices = np.searchsorted(bins, valuetoinsert, side='right') - 1
        indices = np.clip(indices, 0, len(bins) - 2)
    return indices


def datasortedbytime_v2(timearray, valuetoinsert):
    all_indices = []
    
    for bins in timearray:
        # Perform binary search across the time array
        indices = np.searchsorted(bins, valuetoinsert, side='right') - 1
        indices = np.clip(indices, 0, len(bins) - 2)
        
        # Save the result before the loop repeats
        all_indices.append(indices)
        
    return all_indices


def combine_and_average(list1, list2):
    """
    Safely concatenates two lists of arrays, stacks them, and calculates the mean.
    Returns the stacked array, the trial count, and the mean trace.
    """
    # Standard Python list concatenation (much safer before NumPy stacking)
    combined_list = list1 + list2 
    
    # Check if the combined list has any data
    if len(combined_list) > 0:
        stacked_vm = np.vstack(combined_list)
        total_trials = len(stacked_vm)
        mean_vm = np.mean(stacked_vm, axis=0)
        baseline = int(0.2 * sampling_rate)
        mean_baseline = np.mean(mean_vm[0:baseline+1])
        delta_vm = mean_vm - mean_baseline
        
        return stacked_vm, total_trials, delta_vm
    else:
        # Fallback if the mouse did not perform ANY of these trial types
        return np.array([]), 0, np.array([])


def _ws_channel_units(file):
    """Return ``(names, units, scales)`` from a loaded WaveSurfer file's header.

    Byte-strings are decoded. Returns ``([], [], [])`` if the header is absent
    (e.g. the caller already did ``del file['header']``).
    """
    hdr = file.get('header') if isinstance(file, dict) else None
    if not hdr:
        return [], [], []

    def _dec(seq):
        out = []
        for b in np.asarray(seq).ravel():
            out.append(b.decode() if isinstance(b, (bytes, bytearray)) else str(b))
        return out

    try:
        names = _dec(hdr['AIChannelNames'])
        units = _dec(hdr['AIChannelUnits'])
        scales = [float(s) for s in np.asarray(hdr['AIChannelScales']).ravel()]
    except (KeyError, TypeError, ValueError):
        return [], [], []
    return names, units, scales


def ws_channel_factors(file, vm_gain=VM_GAIN, lfp_gain=LFP_GAIN):
    """Multipliers that convert a WaveSurfer channel to the pipeline's units.

    Targets: **Vm -> mV**, **LFP -> uV**.

    Why this is needed
    ------------------
    ``loadDataFile(..., 'double')`` returns each channel in its own NATIVE unit
    (``header['AIChannelUnits']``), because the reader divides the ADC volts by
    ``header['AIChannelScales']`` (documented as "V per native unit"). The native
    unit is a WaveSurfer *setting*, and it changed between recording generations:

      * OLD files (e.g. MTH084/097/098): Vm native = ``V``,  scale = 1.0
        -> the scale carries NO gain, so the raw volts still need ``/vm_gain``:
           mV = V * 1000 / vm_gain          (= *100 with vm_gain=10)
      * NEW files (e.g. MTH103):        Vm native = ``mV``, scale = 0.01
        -> ``scale`` = 0.01 V/mV = 10 V/V, i.e. the x10 amplifier gain is ALREADY
           folded into the scale, so the native mV IS the cell's mV:
           mV = mV * 1                      (applying /vm_gain here would give a
                                             non-physiological ~ -6.6 mV)

    Same story for LFP: OLD native ``V`` (scale 1) -> uV = V * 1e6 / lfp_gain;
    NEW native ``mV`` (scale 0.1 = 100 V/V, gain folded in) -> uV = mV * 1e3.

    General rule: convert the NATIVE unit to the target unit, and apply the
    amplifier-gain divisor ONLY when the channel scale is 1 (i.e. the file stores
    plain ADC volts and the gain has not been folded into the scale).

    Returns
    -------
    dict with keys ``'vm_to_mV'`` and ``'lfp_to_uV'`` (floats). Falls back to the
    historical hardcoded values (100.0 and ``1e6/lfp_gain``) when the header is
    missing or a channel's unit is unrecognized, so old call sites keep working.
    """
    names, units, scales = _ws_channel_units(file)

    def _factor(idx, target, gain):
        """target: 'mV' or 'uV'. Returns the multiplier for channel `idx`."""
        if idx >= len(units):
            return None
        u = units[idx].strip().lower()
        s = scales[idx] if idx < len(scales) else 1.0
        # native -> volts -> target, then divide by gain only if the scale
        # did not already fold the gain in (scale == 1 means plain ADC volts).
        per_volt = {'v': 1.0, 'mv': 1e-3, 'uv': 1e-6, 'µv': 1e-6}.get(u)
        if per_volt is None:
            return None
        volts_per_native = per_volt          # 1 native unit = this many volts
        target_per_volt = {'mV': 1e3, 'uV': 1e6}[target]
        f = volts_per_native * target_per_volt
        if abs(s - 1.0) < 1e-12:             # gain NOT folded into the scale
            f = f / float(gain)
        return f

    # Vm is always analog channel 0. LFP is channel 1 when present (named 'LFP').
    vm_f = _factor(0, 'mV', vm_gain)
    lfp_idx = None
    for i, n in enumerate(names):
        if n.strip().lower() == 'lfp':
            lfp_idx = i
            break
    if lfp_idx is None and len(names) > 1:
        lfp_idx = 1
    lfp_f = _factor(lfp_idx, 'uV', lfp_gain) if lfp_idx is not None else None

    return {
        'vm_to_mV':  float(vm_f) if vm_f is not None else 1000.0 / float(vm_gain),
        'lfp_to_uV': float(lfp_f) if lfp_f is not None else 1e6 / float(lfp_gain),
    }


def wsdata_reader(file, vm_to_mV=None):
    """Concatenate analog channel 0 across sweeps, converted to mV.

    ``vm_to_mV`` — multiplier from the file's native Vm unit to mV. Pass the value
    from :func:`ws_channel_factors` (computed BEFORE ``del file['header']``).
    Defaults to the historical ``100`` (old files: native volts, gain 10).
    """
    if vm_to_mV is None:
        vm_to_mV = ws_channel_factors(file)['vm_to_mV'] if file.get('header') \
            else 1000.0 / VM_GAIN
    wsdatalist = []
    for sweep in file:
        if sweep == 'header':
            continue
        wsdata = file[sweep]['analogScans'][0] * vm_to_mV
        wsdatalist.extend(wsdata)
    return wsdatalist


def process_and_append_sweeps(file_data, dataset, sweep_counter, cur_ini, sample_rate,
                              base_period, inject_period, post_period, metadata,
                              vm_to_mV=None):
    """
    Extracts sweep data, generates current injection arrays, and appends the
    formatted metadata to the master dataset.

    ``vm_to_mV`` — multiplier from the file's NATIVE Vm unit to mV (see
    :func:`ws_channel_factors`). Pass it when the caller has already dropped the
    header. Defaults to the historical ``1000/VM_GAIN`` (= 100), correct for old
    files whose Vm channel is stored in plain volts.
    """
    if vm_to_mV is None:
        vm_to_mV = ws_channel_factors(file_data)['vm_to_mV'] \
            if isinstance(file_data, dict) and file_data.get('header') \
            else 1000.0 / VM_GAIN
    current_sweep_data = []
    current_sweep_inj = []
    for i, sweep in enumerate(k for k in file_data if k != 'header'):
        # Initialize INSIDE the loop so each sweep is a separate, discrete array


        # Extract the analog scan
        analog_scan = file_data[sweep]['analogScans'][0]
        
        # Scenario 1: Standard length sweep
        if len(analog_scan) == int(2 * sample_rate):
            cur_full = ([0] * int(base_period * sample_rate) + 
                        [cur_ini] * int(inject_period * sample_rate) + 
                        [0] * int(post_period * sample_rate))
            current_sweep_inj.extend(cur_full)
            
            # Increment current for the NEXT sweep
            cur_ini += 25  
            
            # Convert Vm to mV (unit-aware: see ws_channel_factors)
            current_sweep_data.extend(list(analog_scan * vm_to_mV))

        # Scenario 2: Irregular length sweep
        else:
            cur_full = [0] * len(analog_scan)
            current_sweep_inj.extend(cur_full)
            current_sweep_data.extend(list(analog_scan * vm_to_mV))
            
    # Build the metadata dictionary for this specific sweep
    meta_files = {
        'Mouse_ID': metadata.get('Mouse_ID'),
        'Mouse_DOB': metadata.get('Mouse_DOB'),
        'Mouse_Strain': metadata.get('Mouse_Strain'),
        'Mouse_Genotype': metadata.get('Mouse_Genotype'),
        'Mouse_sex': metadata.get('Mouse_sex'),
        'Group': metadata.get('Group'),
        'Date': metadata.get('Date'),
        'Brain_Region': metadata.get('Brain_Region'),
        'Brain_Region_Schema': metadata.get('Brain_Region_Schema'),
        'Cell_counter': metadata.get('Cell_counter'),
        'Cell_type':metadata.get('Cell_type'),
        'Treatment': metadata.get('Treatment'),
        'Administration': metadata.get('Administration'),
        'Dose': metadata.get('Dose'),
        'Sweep_type': metadata.get('Sweep_type'),
        'Sweep_counter': sweep_counter,
        'Sweep_ws_sampling_rate': sample_rate,
        'Sweep_ws_Currentinjection': current_sweep_inj,
        'Sweep_ws_Vm': current_sweep_data,
    }
    sweep_counter += 1
            
    # Append to the main dataset, filling with None if the column is missing
    for key in dataset.keys():
        if key in meta_files:
            dataset[key].append(meta_files[key])
        else:
            dataset[key].append(None)
                
    # Return the updated dataset, the updated counter, and the updated cur_ini
    return dataset, sweep_counter, cur_ini


def Rheobase_AP_viewer(v_data, c_data, sampling_rate=20000, height=-15, celltype='MSN'): 
    # FIXED 1: Eliminate floating-point errors by forcing integers
    c_data = np.round(c_data).astype(int)
    
    ms_per_sample = 1000 / sampling_rate
    
    # FIXED 2: Height lowered to -15 to catch APs that don't cross 0mV
    peaks, _ = find_peaks(v_data, height=height) 
    
    # Safety check: if no APs fired at all
    if len(peaks) == 0:
        print("No action potentials detected in any sweep.")
        return 600, None

    c_data_peaks = c_data[peaks]
    
    # FIXED 3: Ignore spontaneous baseline spikes (0 pA) for MSNs
    if celltype != 'CIN':
        c_data_peaks = c_data_peaks[c_data_peaks != 0]
        
    # Re-check if we removed all the peaks (meaning it ONLY fired at baseline)
    if len(c_data_peaks) == 0:
        print("APs only occurred during baseline. No evoked APs detected.")
        return 600, None
    
    # Find all unique current injection levels that elicited at least one AP
    unique_ap_currents = np.sort(np.unique(c_data_peaks))
    rheo = None
    
    # Loop through the successful currents to find the first consecutive pair
    for current in unique_ap_currents:
        if (current + 25) in unique_ap_currents:
            if current < 0:
                rheo = 0
            else:
                rheo = current
            break
            
    # Fallback: If no consecutive APs occurred, default to the first AP found
    if rheo is None:
        print("Warning: No consecutive APs found. Defaulting to first evoked AP.")
        rheo = unique_ap_currents[0]

    # --- Width Calculations ---
    if celltype == 'CIN':
        trial_0 = 8
        trial_duration = 2
        
        # Ensure indices are integers
        start_idx = int(trial_duration * trial_0 * sampling_rate)
        end_idx = int(trial_duration * (trial_0 + 1) * sampling_rate)
        
        v_data_0 = v_data[start_idx:end_idx]
        peaks_0, _ = find_peaks(v_data_0, height=height) 
        
        len_thres = 0.01 # seconds
        widths, heights, left_ips, right_ips = peak_widths(v_data_0, peaks_0, rel_height=0.5, wlen=int(len_thres*sampling_rate)) 
        ap_widths_ms = widths * ms_per_sample
        
        wid_ave = np.mean(ap_widths_ms) if len(ap_widths_ms) > 0 else np.nan
        
    else:
        len_thres = 0.01 # seconds
        widths, heights, left_ips, right_ips = peak_widths(v_data, peaks, rel_height=0.5, wlen=int(len_thres*sampling_rate)) 
        ap_widths_ms = widths * ms_per_sample
    
        # This will now work perfectly because c_data and rheo are both exact integers!
        rheo_mask = (c_data[peaks] == rheo)
        
        ap_wid_index = ap_widths_ms[rheo_mask]
        wid_ave = np.mean(ap_wid_index) if len(ap_wid_index) > 0 else np.nan
        
    return rheo, wid_ave


def Intrinsic_property_analyzer(v_data, c_data, sampling_rate=20000, peak_height=0,
                                celltype='MSN', selected_current_pA=-200):
    if celltype == 'CIN':
        v_cleaned, peaks, thresh_idx, trough_idx = remove_aps_and_interpolate_legacy(
            v_data=v_data, sampling_rate=20000,
            peak_height=peak_height, dvdt_threshold=20)
        v_data = v_cleaned

    base = 0.5     # seconds
    pulse = 0.5    # seconds

    # --- Locate the chosen hyperpolarizing step in the concatenated trace ---
    c_data = np.round(c_data).astype(int)
    step_indices = np.where(c_data == selected_current_pA)[0]
    if len(step_indices) == 0:
        print(f"⚠️ No samples found at {selected_current_pA} pA. "
              f"Falling back to -200 pA.")
        selected_current_pA = -200
        step_indices = np.where(c_data == selected_current_pA)[0]

    step_start = step_indices[0]
    baseline_start = step_start - int(base * sampling_rate)
    step_end = step_start + int(pulse * sampling_rate)

    A = selected_current_pA * 10e-13   # pA -> A  (same scaling convention as original)

    # calculate RMP / resistance from the chosen step
    vm_diff = (np.mean(v_data[baseline_start:step_start])
               - np.mean(v_data[step_start:step_end]))
    vm_diff_to_V = vm_diff * 10e-4
    a_diff = 0 - A
    R = (vm_diff_to_V / a_diff) * 10e-7   # MOhms
    resting_vm = np.mean(v_data[baseline_start:step_start])

    vmrange = 0.1
    last_vm = v_data[step_end]
    ini_vm = np.min(v_data[step_start:step_start + int(vmrange * sampling_rate) + 1])
    vmsag = ini_vm - last_vm
    return resting_vm, R, vmsag


def F_I_Curved(v_data, c_data, sampling_rate = 20000,height = 0):
    pulse = 0.5 # seconds
    indices = np.where((c_data > 0) & (c_data <= 200))[0]  
    jumps = np.where(np.diff(indices) > 1)[0] # the end of pulse
    pulse_starts = [indices[0]]
    for a in jumps:
        pulse_starts.append(indices[a + 1]) # start of the pulse
    vm_under_pulses = []
    for b in pulse_starts:
        vm_under_pulses.append(v_data[b:int(b+(pulse*sampling_rate)+1)])
    fi = {}
    i_list = list(range(25,225,25))
    for i,c in enumerate(vm_under_pulses):
         # adjust based on threshold
        peaks, _ = find_peaks(c, height=height)
        fi[i_list[i]] = len(peaks) / (pulse*sampling_rate)
    return fi


def AP_analyzer(v_data,c_data, rheo, dvdt_threshold=15, height=5, sampling_rate = 20000):
    rheo_indice = np.where(c_data == rheo)[0]
    vm = v_data[rheo_indice[0]:rheo_indice[-1]+1]
    ms_per_sample = 1000 / sampling_rate
    peaks, _ = find_peaks(vm, height=height) 
    len_thres = 0.01 # seconds
    widths, heights, left_ips, right_ips = peak_widths(vm, peaks, rel_height=0.5, wlen=len_thres*sampling_rate) # adjust rel_height to remove AP
    # waveform data
    wavepre = 5 # ms
    wavepost = 5 # ms
    spikes = []
    ap = []
    thres = []
    amplitude = []
    up = []
    down = []
    skipped = 0
    for i in peaks:
        waveform = vm[i-int(wavepre/ms_per_sample):i+int(wavepost/ms_per_sample)+1]
        if len(waveform) < 11:          # too close to the trace edge to analyze; skip
            skipped += 1    
            continue
        spikes.append(waveform)
        # Smooth data for finding threshold, peak upstroke and downstroke, modified from Gemini
        ap_peak = vm[i]
        timefromzero = np.arange(len(waveform)) * ms_per_sample
        smoothed_v = savgol_filter(waveform, window_length=11, polyorder=3)
        dvdt = np.gradient(smoothed_v, timefromzero)
        
        upstroke_idx = np.argmax(dvdt) # Peak Upstroke: Maximum rate of depolarization (Max positive dV/dt, mV/ms)
        peak_upstroke_vel = dvdt[upstroke_idx]
        downstroke_idx = np.argmin(dvdt) # Peak Downstroke: Maximum rate of repolarization (Max negative dV/dt, mV/ms)
        peak_downstroke_vel = dvdt[downstroke_idx]
        # Action Potential Threshold: 
        # We look for this point *before* the peak upstroke to avoid false positives.
        pre_upstroke_dvdt = dvdt[:upstroke_idx]
        threshold_candidates = np.where(pre_upstroke_dvdt >= dvdt_threshold)[0] # Usually defined as the point where dV/dt first exceeds a certain value (e.g., 20 mV/ms)
        # Assuming 'dvdt' is your derivative array for this spike
        #print(f"DEBUG: Max dV/dt for this spike was actually: {np.max(dvdt)}")
        # Check if any candidates actually exist first
        if len(threshold_candidates) > 0:
            threshold_idx = threshold_candidates[0] # Usually -1 (last crossing before peak) or 0
        else:
            print("⚠️ Spike detected, but dV/dt never reached the threshold!")
            # Handle the missing threshold gracefully (e.g., assign NaN or skip)
            continue # <--- This immediately jumps to the next spike, skipping the crash!
        #threshold_idx = threshold_candidates[0]
        threshold_v = waveform[threshold_idx]
        amp = ap_peak - threshold_v
        ap.append(ap_peak)
        thres.append(threshold_v)
        amplitude.append(amp)
        up.append(peak_upstroke_vel)
        down.append(peak_downstroke_vel)
        if skipped:
            print(f"AP_analyzer: skipped {skipped} edge waveforms of {len(peaks)} peaks")
    keys = ['AP_peak_mV', 'AP_threshold_mV', 'Amplitude_mV','Peak_upstroke_mV_ms','Peak_downstroke_mV_ms']
    grouped = [ap,thres,amplitude,up, down]
    ave = {}
    for i, key in enumerate(keys):
        ave[key] = grouped[i]
    return spikes, ave

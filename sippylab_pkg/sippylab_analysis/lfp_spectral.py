# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""LFP filtering and spectral analysis."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from scipy.integrate import simpson

from .config import WS_FS


def bandpass_filter_lfp(data, lowcut, highcut, fs, order=4):
    """
    Applies a zero-phase Butterworth bandpass filter to LFP data.
    Uses Second-Order Sections (SOS) for mathematical stability.
    """
    # 1. Calculate the Nyquist frequency (half the sampling rate)
    nyq = 0.5 * fs
    
    # 2. Normalize the frequencies
    low = lowcut / nyq
    high = highcut / nyq
    
    # 3. Create the filter using 'sos' (highly recommended for bandpass)
    sos = butter(order, [low, high], btype='band', output='sos')
    
    # 4. Apply the filter forward and backward to preserve exact timing
    filtered_data = sosfiltfilt(sos, data)
    
    return filtered_data


def calculate_welch_psd(data, fs, window_sec=2):
    """
    Calculates Power Spectral Density (PSD) using Welch's method.
    BEST FOR LFP DATA. Smoothes out noise by averaging overlapping windows.
    """
    # Calculate how many samples make up the requested time window
    nperseg = int(window_sec * fs)
    
    # scipy's welch function handles the segmentation and averaging automatically
    frequencies, psd = welch(data, fs=fs, nperseg=nperseg)
    
    return frequencies, psd


def calculate_raw_fft(data, fs):
    """
    Calculates the raw Fast Fourier Transform (FFT) of a 1D signal.
    Best for finding exact, distinct frequencies in clean, short signals.
    """
    n = len(data)
    # rfft is optimized for real-valued signals (it ignores the negative mirrored frequencies)
    fft_values = np.fft.rfft(data)
    frequencies = np.fft.rfftfreq(n, d=1/fs)
    
    # Calculate power (magnitude squared)
    power = np.abs(fft_values) ** 2
    
    return frequencies, power


def compute_paper_bandpower(trace, fs, target_band=(1, 3), window_multiplier=10, time_window_min=(10, 11)):
    """
    Calculates frequency band power using Welch's PSD (10*fs window) and integration.
    (Z-scoring step has been completely removed).
    """
    
    # 1. Time Window Slicing (e.g., Minutes 10 to 11 post-injection)
    if time_window_min is not None:
        start_idx = int(time_window_min[0] * 60 * fs)
        end_idx = int(time_window_min[1] * 60 * fs)
        # Safety check to ensure we don't slice past the array
        end_idx = min(end_idx, len(trace)) 
        data_slice = trace[start_idx:end_idx]
    else:
        data_slice = trace
        
    if len(data_slice) == 0:
        print("Warning: Sliced trace is empty. Check your time window.")
        return np.nan, None, None, None
    
    # 2. Estimate PSD using Welch's method directly on the raw trace
    # The paper uses a window size of 10 * fs
    nperseg = int(window_multiplier * fs)
    
    # scipy's welch automatically handles the overlapping segments
    freqs, psd = welch(data_slice, fs=fs, nperseg=nperseg)
    
    # 3. Compute Average Band Power 
    # Create a boolean mask for the specific frequency band (e.g., 1-3 Hz)
    band_mask = (freqs >= target_band[0]) & (freqs <= target_band[1])
    
    # Integrate the area under the PSD curve for those specific frequencies
    if np.any(band_mask):
        band_power = simpson(y=psd[band_mask], x=freqs[band_mask])
    else:
        band_power = np.nan
        
    # Returns the sliced raw trace instead of the z-scored one
    return band_power, freqs, psd, data_slice

# Audit alias
compute_band_power = compute_paper_bandpower

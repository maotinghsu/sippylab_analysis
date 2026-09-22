"""Physical spectral density and display-only frequency integration."""
import numpy as np
from scipy.integrate import trapezoid


def window_mask(spectrum, bounds, onset, fs):
    half = spectrum["effective_window_s"] / 2
    starts = np.rint((onset + spectrum["time_s"] - half) * fs) / fs
    return (starts >= bounds[0] - 1e-9) & (starts + 2*half <= bounds[1] + 1e-9)


def add_normalization(spectrum, bounds, onset, fs, parameters, signal):
    """Retain physical PSD and compute independent absolute comparison-band power."""
    spectrum.update(normalization="none", signal=signal,
                    psd_units="mV²/Hz" if signal == "vm" else "µV²/Hz",
                    power_units="mV²" if signal == "vm" else "µV²")
    power = trapezoid(spectrum["comparison_psd"], spectrum["comparison_frequency_hz"], axis=0)
    for period, span in bounds.items():
        valid = window_mask(spectrum, span, onset, fs) & np.isfinite(power)
        half = spectrum["effective_window_s"]/2
        first = int(np.ceil((span[0]-onset+half)/parameters.spectral_step_s-1e-9))
        last = int(np.floor((span[1]-onset-half)/parameters.spectral_step_s+1e-9))
        expected = max(0, last-first+1)
        coverage = valid.sum()/expected if expected else 0.
        ok = valid.any() and coverage+1e-12 >= parameters.min_coverage
        spectrum[period+"_comparison_power"] = float(np.mean(power[valid])) if ok else np.nan
        spectrum[period+"_comparison_coverage"] = coverage
        spectrum[period+"_comparison_windows"] = int(valid.sum())
        spectrum[period+"_comparison_reason"] = "" if ok else "Insufficient complete comparison-band windows"
    spectrum.pop("comparison_psd")


def finite_mean(values, axis=0):
    values = np.asarray(values, float)
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values, axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def binned_heatmap(spectrum, width, signal=None):
    """Average physical density over display bands, retaining actual bin edges."""
    signal = signal or spectrum.get("signal", "vm")
    frequency = spectrum["frequency_hz"]
    native = spectrum.get("native_frequency_spacing_hz", 1/spectrum["window_s"])
    if not np.isfinite(width) or width + 1e-9 < native:
        raise ValueError(f"Heatmap bin width must be at least native spacing ({native:g} Hz)")
    edges = np.r_[np.arange(frequency[0], frequency[-1], width), frequency[-1]]
    power = []
    for low, high in zip(edges[:-1], edges[1:]):
        interior = frequency[(frequency > low) & (frequency < high)]
        grid = np.r_[low, interior, high]
        # Only interpolate requested band edges, retaining every native interior bin.
        rows = []
        for value in grid:
            right = int(np.searchsorted(frequency, value))
            if right == 0 or (right < len(frequency) and frequency[right] == value):
                rows.append(spectrum["psd"][right])
            else:
                weight = (value-frequency[right-1])/(frequency[right]-frequency[right-1])
                rows.append((1-weight)*spectrum["psd"][right-1]+weight*spectrum["psd"][right])
        power.append(trapezoid(rows, grid, axis=0)/(high-low))
    result = dict(time_s=spectrum["time_s"], frequency_hz=(edges[:-1]+edges[1:])/2,
                  frequency_edges_hz=edges, psd=np.asarray(power),
                  normalization="none", units="mV²/Hz" if signal == "vm" else "µV²/Hz",
                  native_frequency_spacing_hz=native, frequency_bin_hz=width, frequency_bin_widths_hz=np.diff(edges),
                  step_s=spectrum["step_s"], infusion_fraction=spectrum["infusion_fraction"])
    return result

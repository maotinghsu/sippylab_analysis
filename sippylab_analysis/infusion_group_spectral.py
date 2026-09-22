"""PRE-reference normalization and display-only frequency integration."""
import numpy as np
from scipy.integrate import trapezoid


def window_mask(spectrum, bounds, onset, fs):
    half = spectrum["effective_window_s"] / 2
    starts = np.rint((onset + spectrum["time_s"] - half) * fs) / fs
    return (starts >= bounds[0] - 1e-9) & (starts + 2*half <= bounds[1] + 1e-9)


def baseline_zscore(values, selected, eligible=True):
    """Last axis is time; each frequency/band gets its own population SD."""
    values = np.asarray(values, float)
    base = values[..., selected]
    count = np.isfinite(base).sum(axis=-1)
    mean = np.divide(np.nansum(base, axis=-1), count,
                     out=np.full(count.shape, np.nan), where=count > 0)
    variance = np.divide(np.nansum((base-mean[..., None])**2, axis=-1), count,
                         out=np.full(count.shape, np.nan), where=count > 0)
    sd = np.sqrt(variance)
    # Treat roundoff-only fluctuations of a constant spectrum as constant.
    valid = (count >= 2) & np.isfinite(sd) & (sd > 1e-12*np.maximum(np.abs(mean), np.finfo(float).tiny)) & eligible
    z = np.divide(values-mean[..., None], sd[..., None],
                  out=np.full(values.shape, np.nan), where=valid[..., None])
    reason = np.where(~np.asarray(eligible), "Insufficient PRE spectral coverage",
             np.where(count < 2, "Fewer than two valid PRE windows",
             np.where(~valid, "Constant or nonfinite PRE power", "")))
    return dict(values=z, mean=mean, sd=sd, valid_windows=count, reason=reason.tolist())


def add_normalization(spectrum, bounds, onset, fs, parameters, signal):
    """Keep Vm absolute; only LFP receives PRE-reference normalization."""
    normalize = signal == "lfp"
    spectrum["normalization"] = "pre_zscore" if normalize else "none"
    pre = window_mask(spectrum, bounds["pre"], onset, fs)
    spectrum["baseline_window_mask"] = pre
    eligible = not spectrum["pre_spectral_reason"]
    if normalize:
        norm = baseline_zscore(spectrum["psd"], pre, eligible)
        spectrum["psd_zscore"] = norm.pop("values")
        spectrum["psd_baseline"] = norm
    spectrum["baseline_eligible"] = eligible
    for prefix, key, frequency in (("comparison", "comparison_psd", "comparison_frequency_hz"),
                                   ("interval", "bin_psd", "bin_frequency_hz")):
        if not normalize:
            continue
        power = trapezoid(spectrum[key], spectrum[frequency], axis=0)
        valid_pre = pre & np.isfinite(power)
        half = spectrum["effective_window_s"]/2
        first = int(np.ceil((bounds["pre"][0]-onset+half)/parameters.spectral_step_s-1e-9))
        last = int(np.floor((bounds["pre"][1]-onset-half)/parameters.spectral_step_s+1e-9))
        expected = max(0, last-first+1)
        coverage = valid_pre.sum()/expected if expected else 0.
        reference = baseline_zscore(power, pre, coverage+1e-12 >= parameters.min_coverage)
        spectrum[prefix+"_power_zscore"] = reference.pop("values")
        spectrum[prefix+"_baseline"] = dict(reference, coverage=coverage)
    for period, span in bounds.items():
        mask = window_mask(spectrum, span, onset, fs)
        valid = mask & np.isfinite(spectrum["psd"]).all(axis=0)
        period_ok = not spectrum[period+"_spectral_reason"]
        if normalize:
            spectrum[period+"_psd_zscore"] = (finite_mean(spectrum["psd_zscore"][:, valid], axis=1)
                if period_ok else np.full(len(spectrum["frequency_hz"]), np.nan))
        power = trapezoid(spectrum["comparison_psd"], spectrum["comparison_frequency_hz"], axis=0)
        valid = mask & np.isfinite(power)
        # Comparison eligibility is independent of the displayed spectrum range.
        half = spectrum["effective_window_s"]/2
        first = int(np.ceil((span[0]-onset+half)/parameters.spectral_step_s-1e-9))
        last = int(np.floor((span[1]-onset-half)/parameters.spectral_step_s+1e-9))
        expected = max(0, last-first+1)
        coverage = valid.sum()/expected if expected else 0.
        ok = valid.any() and coverage+1e-12 >= parameters.min_coverage
        spectrum[period+"_comparison_power"] = float(np.mean(power[valid])) if ok else np.nan
        if normalize:
            spectrum[period+"_power_zscore"] = float(finite_mean(spectrum["comparison_power_zscore"][valid])) if ok else np.nan
        spectrum[period+"_comparison_coverage"] = coverage
        spectrum[period+"_comparison_windows"] = int(valid.sum())
        spectrum[period+"_comparison_reason"] = ((spectrum["comparison_baseline"]["reason"] if normalize else "") if ok
            else "Insufficient complete comparison-band windows")
    spectrum.pop("comparison_psd")


def finite_mean(values, axis=0):
    values = np.asarray(values, float)
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values, axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def binned_heatmap(spectrum, width, signal=None):
    """Average native density; Vm stays mV²/Hz and LFP uses PRE z-scores."""
    signal = signal or ("vm" if spectrum.get("normalization") == "none" else "lfp")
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
                  normalization="none", units="mV²/Hz",
                  step_s=spectrum["step_s"], infusion_fraction=spectrum["infusion_fraction"])
    if signal == "lfp":
        norm = baseline_zscore(power, spectrum["baseline_window_mask"], spectrum["baseline_eligible"])
        result.update(psd=norm["values"], baseline={k:v for k,v in norm.items() if k != "values"},
                      normalization="pre_zscore", units="z-score")
    return result

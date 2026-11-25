"""Fiber photometry quadrature demodulation and photobleaching models.

Ported from FP_wavesurfer_viewer (v1.8.0) with identical numerical processing:
- Quadrature lock-in demodulation (531 Hz red / 331 Hz green)
- 4th-order zero-phase Butterworth low-pass filtering (default 10 Hz)
- Rational polyphase anti-alias resampling (default 100 Hz)
- Pre-onset baseline fitting (Double exp + offset, Linear fit, Constant mean)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Callable

import numpy as np
from scipy import signal
from scipy.optimize import least_squares, nnls


FP_COLORS = ("red", "green")
DEFAULT_FP_CHANNELS = {"red": 5, "green": 6}
DEFAULT_FP_CARRIERS_HZ = {"red": 531.0, "green": 331.0}

BLEACH_MODELS = (
    ("exp2_offset", "Double exp + offset",
     "Non-increasing bi-exponential with constant asymptote: "
     "F0(t) = A1 * exp(-(t - t0) / tau1) + A2 * exp(-(t - t0) / tau2) + C "
     "(A1, A2 >= 0, tau1 <= tau2, C >= 0)"),
    ("linear", "Linear fit",
     "Ordinary least squares line on saved baseline samples: "
     "F0(t) = intercept + slope * (t - t0)"),
    ("mean", "Constant baseline mean",
     "Mean of saved baseline samples with zero slope: F0(t) = mean"),
)
BLEACH_MODEL_LABELS = {key: label for key, label, _ in BLEACH_MODELS}
BLEACH_MODEL_DESCRIPTIONS = {key: desc for key, _, desc in BLEACH_MODELS}
MIN_BASELINE_SAMPLES = {"exp2_offset": 10, "linear": 2, "mean": 2}

BASELINE_WINDOW_MODES = (
    ("auto_pre_infusion", "Auto pre-infusion"),
    ("pre_window", "PRE window (relative to infusion)"),
    ("manual", "Manual start / end"),
)
DFF_FORMULA = "100 * (envelope - predicted F0) / predicted F0"


def check_cancel(cancel: Callable[[], bool] | None = None) -> None:
    if cancel and cancel():
        raise InterruptedError("Cancelled")


def _json_float(value) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


@dataclass(frozen=True)
class FPDemodParameters:
    red_enabled: bool = False
    red_channel: int = 5
    red_carrier_hz: float = 531.0
    red_virus: str = ""
    red_region: str = ""
    green_enabled: bool = False
    green_channel: int = 6
    green_carrier_hz: float = 331.0
    green_virus: str = ""
    green_region: str = ""
    lowpass_hz: float = 10.0
    output_hz: float = 100.0

    def enabled_colors(self) -> tuple[str, ...]:
        out = []
        if self.red_enabled:
            out.append("red")
        if self.green_enabled:
            out.append("green")
        return tuple(out)

    def channel_spec(self, color: str) -> dict:
        if color not in FP_COLORS:
            raise ValueError(f"Unknown FP color: {color}")
        if color == "red":
            return dict(
                enabled=bool(self.red_enabled),
                channel=int(self.red_channel),
                carrier_hz=float(self.red_carrier_hz),
                virus=str(self.red_virus).strip(),
                brain_region=canonical_fp_region(self.red_region),
            )
        return dict(
            enabled=bool(self.green_enabled),
            channel=int(self.green_channel),
            carrier_hz=float(self.green_carrier_hz),
            virus=str(self.green_virus).strip(),
            brain_region=canonical_fp_region(self.green_region),
        )

    def validate(self, fs: float, reserved_channels: tuple[int, ...] = ()) -> None:
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError("WaveSurfer acquisition sampling rate must be positive.")
        if not np.isfinite(self.lowpass_hz) or not np.isfinite(self.output_hz):
            raise ValueError("FP low-pass and output rate must be finite.")
        if not 0 < self.output_hz <= fs:
            raise ValueError(f"FP output rate must be in (0, {fs:g}] Hz.")
        if not (self.red_enabled or self.green_enabled):
            return
        used = list(reserved_channels)
        for color in self.enabled_colors():
            spec = self.channel_spec(color)
            ch = spec["channel"]
            carrier = spec["carrier_hz"]
            if ch < 1:
                raise ValueError(f"FP {color} channel must be a positive 1-based WaveSurfer index.")
            if ch in used:
                raise ValueError(f"FP {color} channel {ch} conflicts with another selected channel.")
            used.append(ch)
            if not np.isfinite(carrier) or not 0 < carrier < fs / 2:
                raise ValueError(f"FP {color} carrier must be between 0 and {fs / 2:g} Hz.")
            if not 0 < self.lowpass_hz < min(carrier, fs / 2 - carrier, self.output_hz / 2):
                raise ValueError(
                    f"FP low-pass ({self.lowpass_hz:g} Hz) must be below carrier ({carrier:g} Hz), "
                    f"Nyquist distance ({fs / 2 - carrier:g} Hz), and half the output rate ({self.output_hz / 2:g} Hz)."
                )
            if not spec["virus"]:
                raise ValueError(f"Enter the injected virus / sensor label for FP {color}.")
            if not spec["brain_region"]:
                raise ValueError(f"Enter the brain region for FP {color}.")


def canonical_fp_region(region: str) -> str:
    text = str(region or "").strip()
    if text.upper() == "RSP":
        return "RSC"
    return text


def demodulate_fp_channel(
    values: np.ndarray,
    fs: float,
    carrier_hz: float,
    lowpass_hz: float = 10.0,
    output_hz: float = 100.0,
    cancel: Callable[[], bool] | None = None,
    progress: Callable[[str], None] = lambda _: None,
) -> dict:
    """Quadrature lock-in demodulation + zero-phase low-pass + polyphase downsampling."""
    check_cancel(cancel)
    vals = np.asarray(values, dtype=float)
    if vals.ndim != 1:
        raise ValueError("FP channel must be 1-dimensional.")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Acquisition sampling rate must be positive.")
    if not np.isfinite(carrier_hz) or not 0 < carrier_hz < fs / 2:
        raise ValueError(f"Carrier must be between 0 and {fs / 2:g} Hz.")
    if not np.isfinite(output_hz) or not 0 < output_hz <= fs:
        raise ValueError(f"Output rate must be in (0, {fs:g}] Hz.")
    if not np.isfinite(lowpass_hz) or not 0 < lowpass_hz < min(carrier_hz, fs / 2 - carrier_hz, output_hz / 2):
        raise ValueError("Low-pass cutoff must be below the carrier, its distance from Nyquist, and half the output rate.")
    if len(vals) < max(64, int(fs / lowpass_hz)):
        raise ValueError("Recording is too short for the selected FP low-pass cutoff.")
    if not np.all(np.isfinite(vals)):
        raise ValueError("FP samples contain non-finite values.")

    sos = signal.butter(4, lowpass_hz, fs=fs, output="sos")
    pad = min(len(vals) - 1, int(np.ceil(3.0 * fs / lowpass_hz)))
    phase = np.arange(len(vals), dtype=float) * (2.0 * np.pi * carrier_hz / fs)
    centered = vals - np.mean(vals)
    progress("Demodulating in-phase FP component...")
    in_phase = signal.sosfiltfilt(sos, centered * np.cos(phase), padlen=pad)
    check_cancel(cancel)
    progress("Demodulating quadrature FP component...")
    quadrature = signal.sosfiltfilt(sos, centered * np.sin(phase), padlen=pad)
    del phase, centered
    check_cancel(cancel)
    envelope = 2.0 * np.hypot(in_phase, quadrature)
    del in_phase, quadrature

    progress("Anti-alias resampling FP envelope...")
    ratio = (Fraction(str(output_hz)) / Fraction(str(fs))).limit_denominator(100000)
    actual_rate = float(fs * ratio.numerator / ratio.denominator)
    if not np.isclose(actual_rate, output_hz, rtol=1e-8):
        raise ValueError("Choose an FP output rate with a practical rational ratio to acquisition rate.")
    envelope = signal.resample_poly(envelope, ratio.numerator, ratio.denominator, padtype="line")
    check_cancel(cancel)
    time_s = np.arange(len(envelope), dtype=float) / actual_rate
    return dict(
        time_s=time_s,
        envelope=np.asarray(envelope, dtype=float),
        output_hz=actual_rate,
        edge_margin_s=float(3.0 / lowpass_hz),
        carrier_hz=float(carrier_hz),
        lowpass_hz=float(lowpass_hz),
        acquisition_fs_hz=float(fs),
    )


def _safe_exp(rate: float, u: np.ndarray) -> np.ndarray:
    arg = -float(rate) * u
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        values = np.exp(np.clip(arg, -700.0, 500.0))
    return np.where(np.isfinite(arg) & (arg <= 500.0), values, np.nan)


def evaluate_double_exp_offset(fit_params: dict[str, float], times_s: np.ndarray, t0_s: float) -> np.ndarray:
    """Evaluate non-increasing bi-exponential with constant asymptote at `times_s`."""
    u = np.asarray(times_s, dtype=float) - float(t0_s)
    amp1 = float(fit_params["A1"])
    rate1 = float(fit_params["k1_per_s"])
    amp2 = float(fit_params["A2"])
    rate2 = float(fit_params["k2_per_s"])
    offset = float(fit_params["C"])
    return amp1 * _safe_exp(rate1, u) + amp2 * _safe_exp(rate2, u) + offset


def _fit_exp1_offset(
    u: np.ndarray,
    y: np.ndarray,
    ug: np.ndarray,
    yg: np.ndarray,
    span: float,
    k_max: float,
    cancel: Callable[[], bool] | None,
) -> tuple[dict[str, float], float, bool, str]:
    mean_y = float(np.mean(y))
    ks = np.concatenate(([0.0], np.geomspace(1e-5 / span, min(k_max, max(1e-4 / span, 25.0 / span)), 60)))
    ones_g = np.ones_like(ug)
    ones = np.ones_like(u)
    best_cost = np.inf
    best_seed = (0.0, 0.0, mean_y)
    for k in ks:
        check_cancel(cancel)
        e = np.exp(-k * ug)
        coef, res_norm = nnls(np.column_stack((e, ones_g)), yg)
        if res_norm < best_cost:
            best_cost = float(res_norm)
            best_seed = (float(coef[0]), float(k), float(coef[1]))

    def fun(p: np.ndarray) -> np.ndarray:
        check_cancel(cancel)
        return p[0] * np.exp(-p[1] * u) + p[2] - y

    def jac(p: np.ndarray) -> np.ndarray:
        e = np.exp(-p[1] * u)
        return np.column_stack((e, -p[0] * u * e, ones))

    best_sse = float(np.sum((y - max(0.0, mean_y)) ** 2))
    best_params = (0.0, 0.0, max(0.0, mean_y))
    best_success = True
    best_msg = "constant_mean_floor"
    candidate_seeds = [best_seed]
    if best_seed[0] <= 0.0:
        candidate_seeds.append(
            (max(1e-6 * max(1.0, mean_y), float(yg[0] - yg[-1])), 1.0 / span, max(0.0, float(yg[-1])))
        )

    for amp0, k0, c0 in candidate_seeds:
        if amp0 <= 0.0:
            continue
        res = least_squares(
            fun,
            [max(amp0, 1e-12), float(np.clip(k0, 0.0, k_max)), max(0.0, c0)],
            jac=jac,
            bounds=([0.0, 0.0, 0.0], [np.inf, k_max, np.inf]),
            x_scale="jac",
            max_nfev=500,
        )
        sse = float(np.dot(res.fun, res.fun))
        if sse + 1e-18 < best_sse:
            best_sse = sse
            best_params = (float(res.x[0]), float(res.x[1]), float(res.x[2]))
            best_success = bool(res.success)
            best_msg = str(res.message)

    amp, rate, offset = best_params
    scale = max(1.0, abs(mean_y))
    if amp <= 1e-12 * scale or rate <= 0.0:
        amp, rate, offset = 0.0, 0.0, max(0.0, mean_y)
    tau = float(1.0 / rate) if rate > 0.0 else np.inf
    return {"A": float(amp), "k_per_s": float(rate), "tau_s": tau, "C": float(offset)}, best_sse, best_success, best_msg


def fit_double_exp_offset(
    u: np.ndarray,
    y: np.ndarray,
    dt: float,
    cancel: Callable[[], bool] | None = None,
) -> tuple[dict[str, float], float, float, bool, str]:
    """Fit non-increasing bi-exponential + constant asymptote on relative baseline times `u`."""
    span = max(float(u[-1] - u[0]), dt, 1e-3)
    k_max = 1.0 / max(2.0 * dt, 1e-6)
    stride = max(1, len(u) // 1000)
    ug, yg = u[::stride], y[::stride]

    single_params, single_sse, single_ok, single_msg = _fit_exp1_offset(u, y, ug, yg, span, k_max, cancel)
    a_s, k_s, c_s = single_params["A"], single_params["k_per_s"], single_params["C"]

    k_min = 1e-4 / span
    k_top = min(k_max, max(k_min * 10.0, 25.0 / span))
    ks = np.geomspace(k_min, k_top, 24)
    ones_g = np.ones_like(ug)
    ones = np.ones_like(u)
    basis = np.exp(-np.outer(ks, ug))
    best_cost = np.inf
    grid_seed = None
    for i in range(len(ks)):
        check_cancel(cancel)
        for j in range(i + 1, len(ks)):
            coef, res_norm = nnls(np.column_stack((basis[j], basis[i], ones_g)), yg)
            if res_norm < best_cost:
                best_cost = float(res_norm)
                grid_seed = (float(coef[0]), float(ks[j]), float(coef[1]), float(ks[i]), float(coef[2]))

    seeds: list[tuple[float, float, float, float, float]] = []
    if grid_seed is not None:
        seeds.append(grid_seed)
    if a_s > 0.0 and k_s > 0.0:
        seeds.append((0.5 * a_s, min(k_max, 2.0 * k_s), 0.5 * a_s, max(k_min, 0.5 * k_s), c_s))

    def _eval_res(time_u: np.ndarray, sig_y: np.ndarray, ones_vec: np.ndarray):
        def _fun(p: np.ndarray) -> np.ndarray:
            check_cancel(cancel)
            return p[0] * np.exp(-p[1] * time_u) + p[2] * np.exp(-p[3] * time_u) + p[4] - sig_y

        def _jac(p: np.ndarray) -> np.ndarray:
            e1 = np.exp(-p[1] * time_u)
            e2 = np.exp(-p[3] * time_u)
            return np.column_stack((e1, -p[0] * time_u * e1, e2, -p[2] * time_u * e2, ones_vec))

        return _fun, _jac

    fun_g, jac_g = _eval_res(ug, yg, ones_g)
    fun, jac = _eval_res(u, y, ones)

    def _clamp_seed(vec) -> list[float]:
        return [
            max(0.0, float(vec[0])),
            float(np.clip(vec[1], 0.0, k_max)),
            max(0.0, float(vec[2])),
            float(np.clip(vec[3], 0.0, k_max)),
            max(0.0, float(vec[4])),
        ]

    best_sse = single_sse
    best_params = (a_s, k_s, 0.0, 0.0, c_s)
    best_success = single_ok
    best_msg = single_msg

    bounds = ([0.0, 0.0, 0.0, 0.0, 0.0], [np.inf, k_max, np.inf, k_max, np.inf])
    for a1, k1, a2, k2, c0 in seeds:
        x0 = _clamp_seed((a1, k1, a2, k2, c0))
        if stride > 1:
            warm = least_squares(fun_g, x0, jac=jac_g, bounds=bounds, x_scale="jac", max_nfev=1000)
            x0 = _clamp_seed(warm.x)
        res = least_squares(
            fun,
            x0,
            jac=jac,
            bounds=bounds,
            x_scale="jac",
            max_nfev=1500 if stride == 1 else 500,
        )
        sse = float(np.dot(res.fun, res.fun))
        if sse + 1e-18 < best_sse:
            best_sse = sse
            best_params = tuple(float(v) for v in res.x)
            best_success = bool(res.success)
            best_msg = str(res.message)

    a1, k1, a2, k2, offset = best_params
    scale = max(1.0, float(np.mean(y)))
    if a1 <= 1e-12 * scale or k1 <= 0.0:
        a1, k1 = 0.0, 0.0
    if a2 <= 1e-12 * scale or k2 <= 0.0:
        a2, k2 = 0.0, 0.0

    if a1 == 0.0 and a2 > 0.0:
        a1, k1, a2, k2 = a2, k2, 0.0, 0.0
    elif a1 > 0.0 and a2 > 0.0 and k1 < k2:
        a1, k1, a2, k2 = a2, k2, a1, k1

    tau1 = float(1.0 / k1) if k1 > 0.0 else np.inf
    tau2 = float(1.0 / k2) if k2 > 0.0 else np.inf
    params_dict = {
        "A1": float(a1), "k1_per_s": float(k1), "tau1_s": tau1,
        "A2": float(a2), "k2_per_s": float(k2), "tau2_s": tau2,
        "C": float(offset),
    }
    rmse = float(np.sqrt(max(0.0, best_sse) / len(y)))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = float(1.0 - best_sse / ss_tot) if ss_tot > 1e-24 else np.nan
    return params_dict, rmse, r2, best_success, best_msg


def evaluate_bleach_curve(model: str, fit_params: dict[str, float], times_s: np.ndarray, t0_s: float) -> np.ndarray:
    if model not in BLEACH_MODEL_DESCRIPTIONS:
        raise ValueError(f"Unknown bleaching model: {model}")
    if model == "exp2_offset":
        return evaluate_double_exp_offset(fit_params, times_s, t0_s)
    times = np.asarray(times_s, dtype=float)
    if model == "linear":
        return float(fit_params["intercept"]) + float(fit_params["slope_per_s"]) * (times - float(t0_s))
    return np.full(times.shape, float(fit_params["mean"]), dtype=float)


def smooth_fp_trace(values: np.ndarray, output_hz: float, smooth_s: float) -> np.ndarray | None:
    """Zero-phase NaN-aware centered boxcar smoothing for display; returns None when disabled."""
    if smooth_s <= 0.0:
        return None
    vals = np.asarray(values, dtype=float)
    if not len(vals):
        return vals.copy()
    win = max(1, int(round(float(smooth_s) * float(output_hz)))) | 1
    if win <= 1:
        return vals.copy()
    half = win // 2
    finite = np.isfinite(vals)
    safe = np.where(finite, vals, 0.0)
    csum = np.concatenate(([0.0], np.cumsum(safe)))
    ccnt = np.concatenate(([0], np.cumsum(finite.astype(np.int64))))
    idx = np.arange(len(vals))
    lo = np.maximum(0, idx - half)
    hi = np.minimum(len(vals), idx + half + 1)
    counts = ccnt[hi] - ccnt[lo]
    out = np.full(len(vals), np.nan, dtype=float)
    valid = (counts > 0) & finite
    out[valid] = (csum[hi[valid]] - csum[lo[valid]]) / counts[valid]
    return out


def interp_masked(grid: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Linearly interpolate y(x) onto grid, masking out-of-range and non-finite brackets."""
    out = np.full(len(grid), np.nan, dtype=float)
    if not len(grid) or not len(x):
        return out
    in_bounds = (grid >= x[0] - 1e-12) & (grid <= x[-1] + 1e-12)
    if not np.any(in_bounds):
        return out
    g = grid[in_bounds]
    if len(x) == 1:
        val = float(y[0])
        if np.isfinite(val):
            out[in_bounds] = val
        return out
    idx = np.searchsorted(x, g, side="right")
    lo = np.clip(idx - 1, 0, len(x) - 2)
    hi = lo + 1
    x_lo, x_hi = x[lo], x[hi]
    y_lo, y_hi = y[lo], y[hi]
    exact_lo = np.isclose(g, x_lo, rtol=0.0, atol=1e-11)
    exact_hi = np.isclose(g, x_hi, rtol=0.0, atol=1e-11)
    valid_exact_lo = exact_lo & np.isfinite(y_lo)
    valid_exact_hi = exact_hi & np.isfinite(y_hi)
    valid_both = np.isfinite(y_lo) & np.isfinite(y_hi)

    vals = np.full(len(g), np.nan, dtype=float)
    vals[valid_exact_lo] = y_lo[valid_exact_lo]
    vals[valid_exact_hi] = y_hi[valid_exact_hi]
    interp_mask = valid_both & ~exact_lo & ~exact_hi
    denom = x_hi[interp_mask] - x_lo[interp_mask]
    frac = np.where(denom > 0.0, (g[interp_mask] - x_lo[interp_mask]) / denom, 0.0)
    vals[interp_mask] = y_lo[interp_mask] + frac * (y_hi[interp_mask] - y_lo[interp_mask])
    out[in_bounds] = vals
    return out


def _fit_baseline_model(
    u: np.ndarray,
    y: np.ndarray,
    model: str,
    dt: float,
    cancel: Callable[[], bool] | None = None,
) -> tuple[dict[str, float], float, float, bool, str]:
    check_cancel(cancel)
    if model == "exp2_offset":
        return fit_double_exp_offset(u, y, dt, cancel)
    mean_y = float(np.mean(y))
    if model == "linear":
        du = u - float(np.mean(u))
        denom = float(np.dot(du, du))
        slope = float(np.dot(du, y - mean_y) / denom) if denom > 0.0 else 0.0
        intercept = float(mean_y - slope * float(np.mean(u)))
        fitted = intercept + slope * u
        sse = float(np.sum((y - fitted) ** 2))
        rmse = float(np.sqrt(max(0.0, sse) / len(y)))
        ss_tot = float(np.sum((y - mean_y) ** 2))
        r2 = float(1.0 - sse / ss_tot) if ss_tot > 1e-24 else np.nan
        return {"intercept": intercept, "slope_per_s": slope}, rmse, r2, True, "ols_linear"
    if model == "mean":
        sse = float(np.sum((y - mean_y) ** 2))
        rmse = float(np.sqrt(max(0.0, sse) / len(y)))
        r2 = 0.0 if sse > 1e-24 else np.nan
        return {"mean": mean_y}, rmse, r2, True, "constant_mean"
    raise ValueError(f"Unknown bleaching model: {model}")


def fit_fp_bleach(
    time_s: np.ndarray,
    envelope: np.ndarray,
    duration_s: float,
    edge_margin_s: float,
    output_hz: float,
    first_infusion_s: float | None = None,
    *,
    model: str = "exp2_offset",
    baseline_window: str = "auto_pre_infusion",
    baseline_start_s: float = 0.0,
    baseline_end_s: float = 600.0,
    pre_window_s: tuple[float, float] = (-60.0, 0.0),
    smooth_s: float = 0.0,
    cancel: Callable[[], bool] | None = None,
) -> dict:
    """Fit baseline photobleaching model strictly on pre-onset / manual samples and normalize."""
    if model not in BLEACH_MODEL_DESCRIPTIONS:
        raise ValueError(f"Unknown bleaching model: {model}")
    if baseline_window not in {key for key, _ in BASELINE_WINDOW_MODES}:
        raise ValueError(f"Unknown baseline window mode: {baseline_window}")
    times = np.asarray(time_s, dtype=float)
    env = np.asarray(envelope, dtype=float)
    if times.ndim != 1 or env.ndim != 1 or len(times) != len(env) or not len(times):
        raise ValueError("FP time_s and envelope must be nonempty 1-D arrays of equal length.")
    margin = float(edge_margin_s)
    duration = float(duration_s)
    warnings: list[str] = []

    if baseline_window == "auto_pre_infusion":
        if first_infusion_s is None or not np.isfinite(first_infusion_s):
            raise ValueError(
                "No infusion onset found for Auto pre-infusion baseline. "
                "Switch baseline window to Manual start / end."
            )
        fit_start_s = max(margin, float(baseline_start_s))
        fit_end_s = min(float(first_infusion_s), duration - margin)
    elif baseline_window == "pre_window":
        if first_infusion_s is None or not np.isfinite(first_infusion_s):
            raise ValueError("No infusion onset found for PRE window baseline.")
        req_start = float(first_infusion_s) + float(pre_window_s[0])
        req_end = float(first_infusion_s) + float(pre_window_s[1])
        fit_start_s = max(margin, req_start)
        fit_end_s = min(duration - margin, req_end)
        if fit_start_s > req_start + 1e-9 or fit_end_s < req_end - 1e-9:
            warnings.append(f"Clamped PRE baseline inside the {margin:g} s filter edges.")
    else:
        if baseline_end_s > duration + 1e-9 or baseline_start_s >= duration:
            raise ValueError(f"Manual baseline must fall within duration (0 to {duration:.2f} s).")
        fit_start_s = max(margin, float(baseline_start_s))
        fit_end_s = min(duration - margin, float(baseline_end_s))
        if fit_start_s > baseline_start_s + 1e-9 or fit_end_s < baseline_end_s - 1e-9:
            warnings.append(f"Clamped manual baseline inside the {margin:g} s filter edges.")

    if fit_end_s <= fit_start_s:
        raise ValueError(
            f"Baseline end ({fit_end_s:.2f} s) must exceed start ({fit_start_s:.2f} s) "
            f"after excluding {margin:g} s filter edges."
        )

    in_window = (times >= fit_start_s) & (times < fit_end_s)
    finite_base = in_window & np.isfinite(env)
    fit_samples = int(np.count_nonzero(finite_base))
    min_samples = MIN_BASELINE_SAMPLES[model]
    if fit_samples < min_samples:
        raise ValueError(
            f"Need at least {min_samples} valid finite baseline samples for {BLEACH_MODEL_LABELS[model]} "
            f"(found {fit_samples})."
        )

    t_base = times[finite_base]
    y_base = env[finite_base]
    epsilon = max(1e-12, float(np.median(np.abs(y_base))) * 1e-6)
    if float(np.median(y_base)) <= 0.0 or float(np.max(y_base)) <= epsilon:
        raise ValueError("Baseline FP envelope must be positive to compute ΔF/F₀.")

    fit_params, fit_rmse, fit_r2, success, opt_msg = _fit_baseline_model(
        t_base - fit_start_s, y_base, model, 1.0 / float(output_hz), cancel
    )
    if not success:
        warnings.append(f"Optimizer reached limit ({opt_msg}); verify fit visually.")

    check_cancel(cancel)
    predicted_f0 = evaluate_bleach_curve(model, fit_params, times, fit_start_s)
    if not np.all(np.isfinite(predicted_f0[finite_base])) or np.any(predicted_f0[finite_base] <= epsilon):
        raise ValueError("Fitted F₀ is non-positive or non-finite on the baseline window.")

    valid_f0 = np.isfinite(predicted_f0) & (predicted_f0 > epsilon)
    valid_all = np.isfinite(env) & valid_f0
    dff = np.full(len(times), np.nan, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        dff[valid_all] = 100.0 * (env[valid_all] - predicted_f0[valid_all]) / predicted_f0[valid_all]

    interior = (times >= margin) & (times <= duration - margin)
    if np.any(interior & np.isfinite(env) & ~valid_f0):
        warnings.append("Predicted F₀ dropped to near-zero or overflowed outside the baseline; invalid samples are masked.")

    base_dff = dff[finite_base]
    base_mean = float(np.mean(base_dff))
    base_sd = float(np.std(base_dff, ddof=1)) if len(base_dff) > 1 else np.nan
    if not np.isfinite(base_sd) or base_sd <= max(1e-12, abs(base_mean) * 1e-9):
        z_status = "zero_baseline_variance"
        z_score = np.full(len(times), np.nan, dtype=float)
        warnings.append("Baseline ΔF/F₀ variance is zero; Z-score is unavailable.")
    else:
        z_status = "included"
        z_score = (dff - base_mean) / base_sd

    smoothed_dff = smooth_fp_trace(dff, output_hz, smooth_s)
    if z_status == "included":
        smoothed_z = smooth_fp_trace(z_score, output_hz, smooth_s)
    else:
        smoothed_z = np.full(len(times), np.nan, dtype=float) if smooth_s > 0.0 else None

    if model == "exp2_offset":
        base_dur = fit_end_s - fit_start_s
        post_dur = max(0.0, duration - margin - fit_end_s)
        amp_floor = 1e-6 * max(1.0, float(np.median(y_base)))
        active_taus = [
            fit_params[tk]
            for ak, tk in (("A1", "tau1_s"), ("A2", "tau2_s"))
            if fit_params[ak] > amp_floor and np.isfinite(fit_params[tk])
        ]
        if post_dur > base_dur and any(tau > base_dur for tau in active_taus):
            warnings.append("Note: fitted τ exceeds the baseline duration; long-horizon extrapolation carries higher uncertainty.")

    return dict(
        model=model,
        baseline_window=baseline_window,
        fit_start_s=float(fit_start_s),
        fit_end_s=float(fit_end_s),
        fit_samples=fit_samples,
        fit_params={key: _json_float(val) for key, val in fit_params.items()},
        fit_rmse=float(fit_rmse),
        fit_r2=float(fit_r2) if np.isfinite(fit_r2) else np.nan,
        time_s=times,
        envelope=env,
        predicted_f0=predicted_f0,
        dff=dff,
        z_score=z_score,
        z_status=z_status,
        baseline_dff_mean=base_mean,
        baseline_dff_sd=base_sd if np.isfinite(base_sd) else np.nan,
        smoothed_dff=smoothed_dff,
        smoothed_z=smoothed_z,
        warnings=warnings,
        message=" ".join(warnings),
    )


def format_bleach_summary(model: str, fit_params: dict[str, float | None]) -> str:
    if model == "linear":
        return f"F₀(t₀)={fit_params['intercept']:.4g}, slope={fit_params['slope_per_s']:+.3g}/s"
    if model == "mean":
        return f"F₀={fit_params['mean']:.4g}"
    def _fmt(tau):
        return f"{tau:.1f} s" if tau is not None and np.isfinite(tau) else "∞"
    return (
        f"A₁={fit_params['A1']:.4g}, τ₁={_fmt(fit_params.get('tau1_s'))}, "
        f"A₂={fit_params['A2']:.4g}, τ₂={_fmt(fit_params.get('tau2_s'))}, C={fit_params['C']:.4g}"
    )

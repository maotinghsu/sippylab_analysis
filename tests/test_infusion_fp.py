"""Tests for Fiber Photometry lock-in demodulation and photobleaching models."""
import numpy as np
import pytest

from sippylab_analysis.infusion_fp import (
    FPDemodParameters,
    canonical_fp_region,
    demodulate_fp_channel,
    fit_fp_bleach,
)


def _modulated_signal(fs=20000.0, duration_s=120.0):
    n = int(round(fs * duration_s))
    t = np.arange(n, dtype=float) / fs
    t_rel = t
    # Red envelope (531 Hz): exponential decay + cocaine step +5% at t=60s
    red_env = 2.0 + 0.4 * np.exp(-t_rel / 40.0) + 0.12 * (t_rel >= 60.0)
    # Green envelope (331 Hz): flat 1.5 with -10% dip at t=60s
    green_env = 1.5 - 0.15 * (t_rel >= 60.0)
    # Include both carriers + DC offset on separate and combined channels
    phase_r = 2.0 * np.pi * 531.0 * t
    phase_g = 2.0 * np.pi * 331.0 * t
    sig_r = 1.0 + red_env * np.cos(phase_r + 0.35) + 0.3 * green_env * np.sin(phase_g)
    sig_g = 0.5 + green_env * np.sin(phase_g - 0.7) + 0.25 * red_env * np.cos(phase_r)
    return t, sig_r, sig_g, red_env, green_env


def test_canonical_fp_region_and_parameter_validation():
    assert canonical_fp_region(" rsp ") == "RSC"
    assert canonical_fp_region("DMS") == "DMS"

    p = FPDemodParameters(red_enabled=True, red_virus="GRAB-rDA3m", red_region="DMS")
    p.validate(20000.0, reserved_channels=(3, 4))

    bad_conflict = FPDemodParameters(red_enabled=True, red_channel=3, red_virus="v", red_region="DMS")
    with pytest.raises(ValueError, match="conflicts"):
        bad_conflict.validate(20000.0, reserved_channels=(3, 4))

    bad_virus = FPDemodParameters(red_enabled=True, red_virus="", red_region="DMS")
    with pytest.raises(ValueError, match="virus"):
        bad_virus.validate(20000.0)

    bad_region = FPDemodParameters(green_enabled=True, green_virus="g", green_region="")
    with pytest.raises(ValueError, match="brain region"):
        bad_region.validate(20000.0)


def test_demodulate_fp_channel_recovers_amplitude_without_crosstalk():
    fs = 20000.0
    t_hi, sig_r, sig_g, true_r_hi, true_g_hi = _modulated_signal(fs=fs, duration_s=40.0)

    res_r = demodulate_fp_channel(sig_r, fs=fs, carrier_hz=531.0, lowpass_hz=10.0, output_hz=100.0)
    res_g = demodulate_fp_channel(sig_g, fs=fs, carrier_hz=331.0, lowpass_hz=10.0, output_hz=100.0)

    assert res_r["output_hz"] == pytest.approx(100.0)
    assert res_g["output_hz"] == pytest.approx(100.0)
    assert res_r["edge_margin_s"] == pytest.approx(0.3)
    np.testing.assert_allclose(res_r["time_s"], np.arange(len(res_r["envelope"])) / 100.0)

    # Interior outside filter edge margins and step transition (0.5..39.5 s except around t=20s)
    tr = res_r["time_s"]
    mask = (tr >= 1.0) & (tr <= 39.0) & (np.abs(tr - 20.0) > 1.0)
    idx_hi = np.round(tr[mask] * fs).astype(int)
    np.testing.assert_allclose(res_r["envelope"][mask], true_r_hi[idx_hi], rtol=0.01)

    # Check green amplitude away from its 60 s step (which isn't triggered in 40 s -> flat 1.5)
    mask_g = (res_g["time_s"] >= 1.0) & (res_g["time_s"] <= 39.0)
    idx_g_hi = np.round(res_g["time_s"][mask_g] * fs).astype(int)
    np.testing.assert_allclose(res_g["envelope"][mask_g], true_g_hi[idx_g_hi], rtol=0.01)


@pytest.mark.parametrize("model", ["exp2_offset", "linear", "mean"])
def test_fit_fp_bleach_models_and_qc_masking(model):
    rate = 100.0
    duration_s = 180.0
    t = np.arange(int(rate * duration_s), dtype=float) / rate
    edge_margin_s = 0.3
    first_infusion_s = 60.0

    # Synthetic decaying photobleaching curve + noise + post-infusion DA bump
    rng = np.random.default_rng(7)
    base_decay = 0.8 * np.exp(-t / 50.0) + 0.2 * np.exp(-t / 200.0) + 2.0
    if model == "linear":
        base_decay = 2.5 - 0.002 * t
    elif model == "mean":
        base_decay = np.full_like(t, 2.5)
    noise = rng.normal(0.0, 0.005, size=len(t))
    bump = 0.25 * ((t >= 65.0) & (t < 110.0))
    env = base_decay + noise + bump

    # Put huge artifact inside baseline that QC excludes as NaN
    env_qc = env.copy()
    env_qc[(t >= 20.0) & (t < 25.0)] = np.nan

    res = fit_fp_bleach(
        t, env_qc, duration_s, edge_margin_s, rate, first_infusion_s,
        model=model, baseline_window="auto_pre_infusion", smooth_s=1.0,
    )
    assert res["model"] == model
    assert res["z_status"] == "included"
    assert res["fit_start_s"] == pytest.approx(edge_margin_s)
    assert res["fit_end_s"] == pytest.approx(first_infusion_s)
    assert np.all(np.isnan(res["dff"][(t >= 20.0) & (t < 25.0)]))

    # Post bump should stand clearly above ~0% baseline dF/F
    post_mask = (t >= 70.0) & (t < 100.0)
    pre_mask = (t >= 5.0) & (t < 15.0)
    assert np.nanmean(res["dff"][pre_mask]) == pytest.approx(0.0, abs=0.5)
    assert np.nanmean(res["dff"][post_mask]) > 5.0
    assert np.nanmean(res["z_score"][post_mask]) > 5.0
    assert res["smoothed_dff"] is not None


def test_fit_fp_bleach_extrapolation_warning():
    rate = 50.0
    duration_s = 1200.0
    t = np.arange(int(rate * duration_s), dtype=float) / rate
    rng = np.random.default_rng(11)
    # Slow exponential tau ~ 800 s > baseline duration (~60 s) over long post period (1140 s)
    env = 0.5 * np.exp(-t / 800.0) + 2.0 + rng.normal(0.0, 0.002, len(t))
    res = fit_fp_bleach(
        t, env, duration_s, 0.3, rate, 60.0,
        model="exp2_offset", baseline_window="auto_pre_infusion",
    )
    assert any("tau" in w or "τ" in w or "extrapolation" in w for w in res["warnings"])

"""Versioned user-local defaults; never store recording selections or paths."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from dataclasses import asdict
from PyQt5.QtCore import QSettings
_REAL_QSETTINGS = QSettings
from .infusion_figure_layout import GLOBAL_STYLE_KEY, valid_style
from .infusion_group import GroupParameters
from .infusion_group_membership import FirstCharacterizationCriteria
from .infusion_group_plots import (
    DEFAULT_COMPARE_STAT_BINS,
    DEFAULT_TIME_RANGES,
    HeatmapDisplay,
)
from .infusion_group_ap import APRemovalParameters, recording_key
from .infusion_pupil_cleanup import PupilCleanupParameters
from .infusion_group_movement import (MovementParameters, MovementGroupParameters,
    review_signature, MOVEMENT_TYPES)
from .infusion_group_fp import FPAnalysisParameters


_PYTEST_SETTINGS_DIR = None


def _pytest_qsettings():
    """Return an isolated per-test QSettings store so test runs never touch user settings."""
    global _PYTEST_SETTINGS_DIR
    if _PYTEST_SETTINGS_DIR is None:
        _PYTEST_SETTINGS_DIR = tempfile.TemporaryDirectory(prefix="sippylab_pytest_settings_")
        atexit.register(_PYTEST_SETTINGS_DIR.cleanup)
    test_id = os.environ.get("PYTEST_CURRENT_TEST", "pytest").rsplit(" (", 1)[0]
    digest = hashlib.sha256(f"{os.getpid()}::{test_id}".encode("utf-8")).hexdigest()[:16]
    return _REAL_QSETTINGS(str(Path(_PYTEST_SETTINGS_DIR.name) / f"{digest}.ini"), _REAL_QSETTINGS.IniFormat)


def _normalize_time_ranges(raw, *, strict=False):
    out = {k: dict(v) for k, v in DEFAULT_TIME_RANGES.items()}
    if not isinstance(raw, dict):
        return out
    for key, defaults in DEFAULT_TIME_RANGES.items():
        cfg = raw.get(key)
        if cfg is None:
            continue
        if not isinstance(cfg, dict):
            if strict:
                raise ValueError(f"Invalid time range configuration for {key}")
            continue
        try:
            full = bool(cfg.get("full", defaults["full"]))
            start_s = float(cfg.get("start_s", defaults["start_s"]))
            end_s = float(cfg.get("end_s", defaults["end_s"]))
            if not (np.isfinite(start_s) and np.isfinite(end_s) and end_s > start_s):
                raise ValueError(f"Time range end_s must exceed start_s for {key}")
            out[key] = dict(full=full, start_s=start_s, end_s=end_s)
        except (TypeError, ValueError):
            if strict:
                raise
    return out


def _normalize_compare_stat_bins(raw, *, strict=False):
    out = dict(DEFAULT_COMPARE_STAT_BINS)
    if not isinstance(raw, dict):
        return out
    for key, default_val in DEFAULT_COMPARE_STAT_BINS.items():
        if key not in raw:
            continue
        try:
            val = float(raw[key])
            if not np.isfinite(val) or val <= 0:
                raise ValueError(f"Compare stat bin width must be positive for {key}")
            out[key] = val
        except (TypeError, ValueError):
            if strict:
                raise
    return out


class GroupSettings:
    def __init__(self, store=None):
        if isinstance(store, GroupSettings):
            self.store = store.store
        elif store is not None:
            self.store = store
        elif QSettings is not _REAL_QSETTINGS:
            self.store = QSettings("Sippylab", "InfusionGroup")
        elif os.environ.get("PYTEST_CURRENT_TEST"):
            self.store = _pytest_qsettings()
        else:
            self.store = QSettings("Sippylab", "InfusionGroup")

    def load(self):
        defaults = asdict(GroupParameters())
        display = {s: asdict(HeatmapDisplay.for_signal(s)) for s in ("vm", "lfp")}
        key = next((k for k in ("setup_v5", "setup_v4", "setup_v3", "setup_v2", "setup_v1") if self.store.contains(k)), "setup_v5")
        try:
            saved = json.loads(self.store.value(key, "{}"))
        except (TypeError, ValueError):
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
        incoming = saved.get("parameters", {})
        if isinstance(incoming, dict):
            if key not in {"setup_v4", "setup_v5"} and "moving_window_s" not in incoming and "interval_s" in incoming:
                incoming = dict(incoming, moving_window_s=incoming["interval_s"])
                if "moving_step_s" not in incoming and isinstance(incoming["interval_s"], (int, float)):
                    incoming["moving_step_s"] = min(1., incoming["interval_s"])
            if key != "setup_v5":
                incoming = dict(incoming, interval_s=5., movement_interval_s=5.,
                                ramp_require_three=False, ramp_min_accepted_sweeps=3)
            candidate = {k: incoming.get(k, v) for k, v in defaults.items()}
            try:
                GroupParameters(**candidate).validate()
                defaults = candidate
            except (TypeError, ValueError):
                # Restore coupled controls together, falling back only invalid groups.
                groups = [("pre_start_s", "pre_end_s"), ("post_start_s", "post_end_s"),
                          ("sd_pre_start_s", "sd_pre_end_s"), ("sd_post_start_s", "sd_post_end_s"),
                          ("spectral_window_s", "spectral_step_s"),
                          ("moving_window_s", "moving_step_s")]
                groups += [(p+"_low_hz", p+"_high_hz") for p in ("lfp", "bin_power", "comparison_power", "vm_frequency", "lfp_frequency")]
                handled = {k for g in groups for k in g}
                groups += [(k,) for k in defaults if k not in handled]
                for group in groups:
                    trial = dict(defaults, **{k: candidate[k] for k in group})
                    try:
                        GroupParameters(**trial).validate()
                        defaults = trial
                    except (TypeError, ValueError):
                        pass
        incoming = saved.get("display_settings", {})
        for signal in display:
            try:
                config = incoming.get("heatmaps", {}).get(signal, {})
                candidate = {k: config.get(k, v) for k, v in display[signal].items()}
                if (key == "setup_v1" or key == "setup_v2" and signal == "lfp"):
                    # Old z-score colors are incompatible with absolute PSD.
                    candidate.update(auto_color=True, color_min=0., color_max=1., scale="linear")
                HeatmapDisplay(**candidate).validate(signal)
                display[signal] = candidate
            except (AttributeError, TypeError, ValueError):
                pass
            display[signal]["frequency_bin_hz"] = max(display[signal]["frequency_bin_hz"], 1/defaults["spectral_window_s"])
        mode = incoming.get("interval_mode", "absolute") if isinstance(incoming, dict) else "absolute"
        time_ranges = _normalize_time_ranges(incoming.get("time_ranges") if isinstance(incoming, dict) else None)
        compare_stat_bins = _normalize_compare_stat_bins(incoming.get("compare_stat_bins") if isinstance(incoming, dict) else None)
        return defaults, dict(
            heatmaps=display,
            figure_layouts=self.load_figure_layouts(),
            interval_mode=mode if mode in {"absolute", "delta"} else "absolute",
            time_ranges=time_ranges,
            compare_stat_bins=compare_stat_bins,
        )

    def load_figure_layouts(self):
        try:
            value = json.loads(self.store.value("figure_layouts_v1", "{}"))
            return value if isinstance(value, dict) else {}
        except (TypeError, ValueError):
            return {}

    def save_figure_layout(self, key, layout):
        value = self.load_figure_layouts()
        value[key] = layout
        self.store.setValue("figure_layouts_v1", json.dumps(value))
        self.store.sync()

    def load_default_figure_style(self):
        raw = self.load_figure_layouts().get(GLOBAL_STYLE_KEY)
        return {k: float(v) for k, v in raw.items()} if valid_style(raw) else {}

    def save_default_figure_style(self, style):
        if not valid_style(style):
            raise ValueError("Invalid default figure style")
        value = self.load_figure_layouts()
        if style:
            value[GLOBAL_STYLE_KEY] = {k: float(v) for k, v in style.items()}
        else:
            value.pop(GLOBAL_STYLE_KEY, None)
        self.store.setValue("figure_layouts_v1", json.dumps(value))
        self.store.sync()

    def clear_default_figure_style(self):
        value = self.load_figure_layouts()
        if GLOBAL_STYLE_KEY in value:
            value.pop(GLOBAL_STYLE_KEY, None)
            self.store.setValue("figure_layouts_v1", json.dumps(value))
            self.store.sync()

    def save(self, parameters, display_settings):
        GroupParameters(**parameters).validate()
        for signal, config in display_settings["heatmaps"].items():
            HeatmapDisplay(**config).validate(signal)
        normalized_display = dict(display_settings)
        normalized_display["time_ranges"] = _normalize_time_ranges(display_settings.get("time_ranges"), strict=True)
        normalized_display["compare_stat_bins"] = _normalize_compare_stat_bins(display_settings.get("compare_stat_bins"), strict=True)
        self.store.setValue("setup_v5", json.dumps(dict(parameters=parameters, display_settings=normalized_display)))
        self.store.sync()

    def reset(self):
        self.store.remove("resistance_parameters_v1")
        self.store.remove("setup_v1")
        self.store.remove("setup_v2")
        self.store.remove("setup_v3")
        self.store.remove("setup_v4")
        self.store.remove("setup_v5")
        self.store.remove("movement_parameters_v1")
        self.store.remove("membrane_parameters_v1")
        self.store.remove("movement_group_parameters_v1")
        self.store.remove("movement_group_parameters_v2")
        self.store.remove("first_characterization_criteria_v1")
        self.store.remove("pupil_comparison_parameters_v1")
        self.store.remove("fp_parameters_v1")
        self.store.sync()

    def load_ap(self, row):
        default = APRemovalParameters.for_cell_type(row["cell_type"])
        try:
            saved = json.loads(self.store.value("ap_recordings_v1/"+recording_key(row), "null"))
            result = APRemovalParameters(**saved) if isinstance(saved, dict) else default
            result.validate()
            return result
        except (TypeError, ValueError):
            return default

    def load_pupil_cleanup(self, row):
        try:
            saved = json.loads(self.store.value("pupil_cleanup_v1/"+recording_key(row), "{}"))
            return PupilCleanupParameters(**saved).validate()
        except (KeyError, TypeError, ValueError):
            return PupilCleanupParameters()

    def save_pupil_cleanup(self, row, parameters):
        parameters.validate()
        self.store.setValue("pupil_cleanup_v1/"+recording_key(row), json.dumps(asdict(parameters)))
        self.store.sync()

    def save_ap(self, row, parameters):
        parameters.validate()
        self.store.setValue("ap_recordings_v1/"+recording_key(row), json.dumps(asdict(parameters)))
        self.store.sync()

    def load_movement(self):
        defaults = asdict(MovementParameters())
        try:
            saved = json.loads(self.store.value("movement_parameters_v1", "{}"))
            if isinstance(saved, dict):
                candidate = {key: saved.get(key, value) for key, value in defaults.items()}
                MovementParameters(**candidate).validate()
                return candidate
        except (TypeError, ValueError):
            pass
        return defaults

    def save_movement(self, parameters):
        parameters.validate()
        self.store.setValue("movement_parameters_v1", json.dumps(asdict(parameters)))
        self.store.sync()

    def load_movement_group(self):
        for key in ("movement_group_parameters_v2", "movement_group_parameters_v1"):
            if not self.store.contains(key):
                continue
            try:
                saved = json.loads(self.store.value(key, "{}"))
                parameters = MovementGroupParameters.from_value(saved)
                parameters.validate()
                return parameters
            except (TypeError, ValueError):
                pass
        return MovementGroupParameters()

    def save_movement_group(self, parameters):
        parameters.validate()
        self.store.setValue("movement_group_parameters_v2", json.dumps(asdict(parameters)))
        self.store.sync()

    def load_movement_reviews(self, row, parameters):
        try:
            saved = json.loads(self.store.value("movement_reviews_v1/"+review_signature(row, parameters), "{}"))
        except (TypeError, ValueError):
            saved = {}
        signature = review_signature(row, parameters)
        return {name: value for name, value in saved.items() if name in MOVEMENT_TYPES
                and isinstance(value, dict) and value.get("signature") == signature
                and value.get("status") in {"approved", "rejected"}} if isinstance(saved, dict) else {}

    def save_movement_review(self, row, parameters, name, status):
        if name not in MOVEMENT_TYPES or status not in {"approved", "rejected"}:
            raise ValueError("Unknown movement QC decision")
        signature = review_signature(row, parameters)
        reviews = self.load_movement_reviews(row, parameters)
        reviews[name] = dict(status=status, signature=signature)
        self.store.setValue("movement_reviews_v1/"+signature, json.dumps(reviews))
        self.store.sync()
        return reviews

    def load_first_characterization(self):
        defaults = asdict(FirstCharacterizationCriteria())
        try:
            saved = json.loads(self.store.value("first_characterization_criteria_v1", "{}"))
            if isinstance(saved, dict):
                candidate = {key: saved.get(key, value) for key, value in defaults.items()}
                criteria = FirstCharacterizationCriteria(**candidate)
                criteria.validate()
                return criteria
        except (TypeError, ValueError):
            pass
        return FirstCharacterizationCriteria()

    def save_first_characterization(self, criteria):
        criteria.validate()
        self.store.setValue("first_characterization_criteria_v1", json.dumps(asdict(criteria)))
        self.store.sync()

    def load_pupil_comparison(self):
        defaults = dict(cocaine_dose_mg_kg=None, saline_dose_mg_kg=None, interval_s=1.0, min_coverage=0.8)
        try:
            saved = json.loads(self.store.value("pupil_comparison_parameters_v1", "{}"))
            if isinstance(saved, dict):
                candidate = dict(defaults)
                for key in ("cocaine_dose_mg_kg", "saline_dose_mg_kg"):
                    val = saved.get(key)
                    if val is not None:
                        num = float(val)
                        if not np.isfinite(num) or num < 0:
                            raise ValueError("Invalid dose")
                        candidate[key] = num
                interval_s = float(saved.get("interval_s", defaults["interval_s"]))
                min_coverage = float(saved.get("min_coverage", defaults["min_coverage"]))
                if not np.isfinite(interval_s) or interval_s <= 0:
                    raise ValueError("Invalid bin width")
                if not np.isfinite(min_coverage) or not (0.01 <= min_coverage <= 1.0):
                    raise ValueError("Invalid minimum coverage")
                candidate["interval_s"] = interval_s
                candidate["min_coverage"] = min_coverage
                return candidate
        except (TypeError, ValueError):
            pass
        return defaults

    def save_pupil_comparison(self, values):
        data = values if isinstance(values, dict) else asdict(values)
        interval_s = float(data["interval_s"])
        min_coverage = float(data["min_coverage"])
        if not np.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("Pupil bin width must be positive")
        if not np.isfinite(min_coverage) or not (0 < min_coverage <= 1):
            raise ValueError("Pupil coverage must be in (0, 1]")
        payload = dict(
            cocaine_dose_mg_kg=(float(data["cocaine_dose_mg_kg"])
                                if data.get("cocaine_dose_mg_kg") is not None else None),
            saline_dose_mg_kg=(float(data["saline_dose_mg_kg"])
                               if data.get("saline_dose_mg_kg") is not None else None),
            interval_s=interval_s,
            min_coverage=min_coverage,
        )
        for key in ("cocaine_dose_mg_kg", "saline_dose_mg_kg"):
            if payload[key] is not None and (not np.isfinite(payload[key]) or payload[key] < 0):
                raise ValueError("Treatment doses must be finite and nonnegative")
        self.store.setValue("pupil_comparison_parameters_v1", json.dumps(payload))
        self.store.sync()

    def load_fp(self):
        defaults = asdict(FPAnalysisParameters())
        try:
            saved = json.loads(self.store.value("fp_parameters_v1", "{}"))
            if isinstance(saved, dict):
                candidate = {key: saved.get(key, val) for key, val in defaults.items()}
                params = FPAnalysisParameters(**candidate)
                params.validate()
                return params
        except (TypeError, ValueError):
            pass
        return FPAnalysisParameters()

    def save_fp(self, parameters):
        parameters.validate()
        self.store.setValue("fp_parameters_v1", json.dumps(asdict(parameters)))
        self.store.sync()

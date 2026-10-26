"""Versioned user-local defaults; never store recording selections or paths."""
import json
from dataclasses import asdict
from PyQt5.QtCore import QSettings
from .infusion_group import GroupParameters
from .infusion_group_plots import HeatmapDisplay
from .infusion_group_ap import APRemovalParameters, recording_key
from .infusion_pupil_cleanup import PupilCleanupParameters
from .infusion_group_movement import (MovementParameters, MovementGroupParameters,
    review_signature, MOVEMENT_TYPES)


class GroupSettings:
    def __init__(self, store=None):
        self.store = store if store is not None else QSettings("Sippylab", "InfusionGroup")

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
            candidate = {k: incoming.get(k, v) for k,v in defaults.items()}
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
                candidate = {k: config.get(k,v) for k,v in display[signal].items()}
                if (key == "setup_v1" or key == "setup_v2" and signal == "lfp"):
                    # Old z-score colors are incompatible with absolute PSD.
                    candidate.update(auto_color=True, color_min=0., color_max=1., scale="linear")
                HeatmapDisplay(**candidate).validate(signal)
                display[signal] = candidate
            except (AttributeError, TypeError, ValueError):
                pass
            display[signal]["frequency_bin_hz"] = max(display[signal]["frequency_bin_hz"], 1/defaults["spectral_window_s"])
        mode = incoming.get("interval_mode", "absolute") if isinstance(incoming, dict) else "absolute"
        return defaults, dict(heatmaps=display, figure_layouts=self.load_figure_layouts(),
                              interval_mode=mode if mode in {"absolute", "delta"} else "absolute")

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

    def save(self, parameters, display_settings):
        GroupParameters(**parameters).validate()
        for signal, config in display_settings["heatmaps"].items():
            HeatmapDisplay(**config).validate(signal)
        self.store.setValue("setup_v5", json.dumps(dict(parameters=parameters, display_settings=display_settings)))
        self.store.sync()

    def reset(self):
        self.store.remove("resistance_parameters_v1")
        self.store.remove("setup_v1")
        self.store.remove("setup_v2")
        self.store.remove("setup_v3")
        self.store.remove("setup_v4")
        self.store.remove("setup_v5")
        self.store.remove("movement_parameters_v1")
        self.store.remove("movement_group_parameters_v1")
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
        try:
            saved = json.loads(self.store.value("movement_group_parameters_v1", "{}"))
            parameters = MovementGroupParameters(**saved)
            parameters.validate()
            return parameters
        except (TypeError, ValueError):
            return MovementGroupParameters()

    def save_movement_group(self, parameters):
        parameters.validate()
        self.store.setValue("movement_group_parameters_v1", json.dumps(asdict(parameters)))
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

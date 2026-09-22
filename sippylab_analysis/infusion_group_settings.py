"""Versioned user-local defaults; never store recording selections or paths."""
import json
from dataclasses import asdict
from PyQt5.QtCore import QSettings
from .infusion_group import GroupParameters
from .infusion_group_plots import HeatmapDisplay


class GroupSettings:
    def __init__(self, store=None):
        self.store = store if store is not None else QSettings("Sippylab", "InfusionGroup")

    def load(self):
        defaults = asdict(GroupParameters())
        display = {s: asdict(HeatmapDisplay()) for s in ("vm", "lfp")}
        try:
            saved = json.loads(self.store.value("setup_v1", "{}"))
        except (TypeError, ValueError):
            saved = {}
        if not isinstance(saved, dict):
            saved = {}
        incoming = saved.get("parameters", {})
        if isinstance(incoming, dict):
            candidate = {k: incoming.get(k, v) for k,v in defaults.items()}
            try:
                GroupParameters(**candidate).validate()
                defaults = candidate
            except (TypeError, ValueError):
                # Restore coupled controls together, falling back only invalid groups.
                groups = [("pre_start_s", "pre_end_s"), ("post_start_s", "post_end_s"),
                          ("sd_pre_start_s", "sd_pre_end_s"), ("sd_post_start_s", "sd_post_end_s"),
                          ("spectral_window_s", "spectral_step_s")]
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
                HeatmapDisplay(**candidate).validate()
                display[signal] = candidate
            except (AttributeError, TypeError, ValueError):
                pass
            display[signal]["frequency_bin_hz"] = max(display[signal]["frequency_bin_hz"], 1/defaults["spectral_window_s"])
        return defaults, dict(heatmaps=display)

    def save(self, parameters, display_settings):
        GroupParameters(**parameters).validate()
        for config in display_settings["heatmaps"].values():
            HeatmapDisplay(**config).validate()
        self.store.setValue("setup_v1", json.dumps(dict(parameters=parameters, display_settings=display_settings)))
        self.store.sync()

    def reset(self):
        self.store.remove("setup_v1")
        self.store.sync()

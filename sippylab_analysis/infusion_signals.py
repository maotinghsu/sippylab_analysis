"""Signal availability and recording length for patched and unpatched sessions."""
import numpy as np

RECORDING_MODES = {"vm_lfp": "Vm + LFP", "lfp_only": "LFP only — no patch"}
EPHYS_FIELDS = {"vm": "vm_mV", "lfp": "lfp_uV"}
BEHAVIOR_SIGNALS = ("pupil", "whisker", "face", "piezo")


def recording_mode(session):
    ws = session["wavesurfer"]
    mode = session.get("metadata", {}).get("recording_mode", ws.get("recording_mode", "vm_lfp"))
    if mode not in RECORDING_MODES:
        raise ValueError(f"Unknown recording type: {mode}")
    if ws.get("recording_mode", mode) != mode:
        raise ValueError("Session and WaveSurfer recording types disagree")
    return mode


def ephys_fields(session):
    return {"lfp": "lfp_uV"} if recording_mode(session) == "lfp_only" else dict(EPHYS_FIELDS)


def available_signals(session):
    return tuple(ephys_fields(session)) + BEHAVIOR_SIGNALS


def waveform_sample_count(wavesurfer, mode=None):
    """Use acquired LFP, never a placeholder Vm, as the common WS timebase."""
    mode = mode or wavesurfer.get("recording_mode", "vm_lfp")
    if mode not in RECORDING_MODES:
        raise ValueError(f"Unknown recording type: {mode}")
    if mode == "lfp_only" and "vm_mV" in wavesurfer:
        raise ValueError("LFP-only recordings must not contain a Vm trace")
    fs = float(wavesurfer["sampling_rate_hz"])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid WaveSurfer sampling rate")
    fields = ["lfp_uV", "do3_sync_V", "do2_syringe_V"]
    if mode == "vm_lfp":
        fields.append("vm_mV")
    lengths = []
    for field in fields:
        if field not in wavesurfer:
            raise ValueError(f"{mode}: missing acquired signal {field}")
        values = np.asarray(wavesurfer[field])
        if values.ndim != 1 or not len(values):
            raise ValueError(f"{field}: expected a nonempty one-dimensional trace")
        lengths.append(len(values))
    if len(set(lengths)) != 1:
        raise ValueError("WaveSurfer LFP/Vm/TTL signal lengths differ")
    return lengths[0]

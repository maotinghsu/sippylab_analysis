"""Signal availability and recording length for multi-modal infusion sessions."""
import numpy as np

RECORDING_MODES = {
    "vm_lfp": "Vm + LFP",
    "lfp_only": "LFP only — no patch",
    "fp_only": "Fiber photometry only — no patch",
    "lfp_fp": "LFP + Fiber photometry — no patch",
    "vm_fp": "Vm + Fiber photometry",
    "vm_lfp_fp": "Vm + LFP + Fiber photometry",
    "vm_only": "Vm only",
}
PATCHED_MODES = {"vm_lfp", "vm_fp", "vm_lfp_fp", "vm_only"}
EPHYS_FIELDS = {"vm": "vm_mV", "lfp": "lfp_uV"}
BEHAVIOR_SIGNALS = ("pupil", "whisker", "face", "piezo")


def mode_from_channels(*, vm=False, lfp=False, fp_red=False, fp_green=False):
    has_fp = bool(fp_red or fp_green)
    if vm and lfp and has_fp:
        return "vm_lfp_fp"
    if vm and lfp:
        return "vm_lfp"
    if vm and has_fp:
        return "vm_fp"
    if vm:
        return "vm_only"
    if lfp and has_fp:
        return "lfp_fp"
    if lfp:
        return "lfp_only"
    if has_fp:
        return "fp_only"
    raise ValueError("Select at least one recorded neural signal (Vm, LFP, FP Red, or FP Green).")


def recording_mode(session):
    ws = session["wavesurfer"]
    mode = session.get("metadata", {}).get("recording_mode", ws.get("recording_mode", "vm_lfp"))
    if mode not in RECORDING_MODES:
        raise ValueError(f"Unknown recording type: {mode}")
    if ws.get("recording_mode", mode) != mode:
        raise ValueError("Session and WaveSurfer recording types disagree")
    return mode


def mode_has_vm(mode):
    return mode in PATCHED_MODES


def mode_has_lfp(mode):
    return mode in {"vm_lfp", "lfp_only", "lfp_fp", "vm_lfp_fp"}


def mode_has_fp(mode):
    return mode in {"fp_only", "lfp_fp", "vm_fp", "vm_lfp_fp"}


def has_video(session):
    video = session.get("video")
    if not isinstance(video, dict):
        return False
    return bool(video.get("available", True) and "cam0" in video)


def has_piezo(session):
    piezo = session.get("piezo")
    if not isinstance(piezo, dict):
        return False
    return bool(piezo.get("available", True) and "samples" in piezo)


def fp_channels(session):
    channels = session.get("fiber_photometry", {}).get("channels", {})
    out = []
    if "red" in channels:
        out.append("fp_red")
    if "green" in channels:
        out.append("fp_green")
    return tuple(out)


def session_channels(session):
    mode = recording_mode(session)
    fp = session.get("fiber_photometry", {}).get("channels", {})
    return {
        "vm": mode_has_vm(mode),
        "lfp": mode_has_lfp(mode),
        "fp_red": "red" in fp,
        "fp_green": "green" in fp,
        "video": has_video(session),
        "piezo": has_piezo(session),
    }


def ephys_fields(session):
    mode = recording_mode(session)
    fields = {}
    if mode_has_vm(mode):
        fields["vm"] = "vm_mV"
    if mode_has_lfp(mode):
        fields["lfp"] = "lfp_uV"
    return fields


def available_signals(session):
    signals = list(ephys_fields(session))
    signals.extend(fp_channels(session))
    if has_video(session):
        signals.extend(("pupil", "whisker", "face"))
    if has_piezo(session):
        signals.append("piezo")
    return tuple(signals)


def waveform_sample_count(wavesurfer, mode=None):
    """Return WaveSurfer sample count without fabricating unrecorded Vm/LFP traces."""
    mode = mode or wavesurfer.get("recording_mode", "vm_lfp")
    if mode not in RECORDING_MODES:
        raise ValueError(f"Unknown recording type: {mode}")
    if not mode_has_vm(mode) and "vm_mV" in wavesurfer:
        raise ValueError(f"{mode} recordings must not contain a Vm trace")
    if not mode_has_lfp(mode) and "lfp_uV" in wavesurfer:
        raise ValueError(f"{mode} recordings must not contain an LFP trace")
    fs = float(wavesurfer["sampling_rate_hz"])
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid WaveSurfer sampling rate")
    required = []
    if mode_has_vm(mode):
        required.append("vm_mV")
    if mode_has_lfp(mode):
        required.append("lfp_uV")
    if mode in {"vm_lfp", "lfp_only"}:
        required.extend(("do3_sync_V", "do2_syringe_V"))
    for field in required:
        if field not in wavesurfer:
            raise ValueError(f"{mode}: missing acquired signal {field}")
    present = [field for field in ("vm_mV", "lfp_uV", "do3_sync_V", "do2_syringe_V") if field in wavesurfer]
    lengths = []
    for field in present:
        values = np.asarray(wavesurfer[field])
        if values.ndim != 1 or not len(values):
            raise ValueError(f"{field}: expected a nonempty one-dimensional trace")
        lengths.append(len(values))
    if "sample_count" in wavesurfer:
        count = int(wavesurfer["sample_count"])
        if count <= 0:
            raise ValueError("Invalid WaveSurfer sample_count")
        lengths.append(count)
    if not lengths:
        raise ValueError(f"{mode}: missing WaveSurfer sample count or traces")
    if len(set(lengths)) != 1:
        raise ValueError("WaveSurfer LFP/Vm/TTL signal lengths differ")
    return lengths[0]

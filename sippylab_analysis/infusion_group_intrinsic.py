"""Read-only saved intrinsic and optical tests; no detection or recalculation."""
import h5py
import numpy as np
from matplotlib.figure import Figure

from .infusion_dataset import SUPPORTED_SCHEMAS, _read_node
from .infusion_group_traces import check_source
from .video_storage import check_cancel


def load_saved_cell_test(row, kind, cancel=lambda: False):
    """Read one cell's selected tests, never its infusion/video/session arrays."""
    if kind not in {"intrinsic", "optopatch"}:
        raise ValueError("Unknown saved test")
    if row.get("raw_cell_id") is None:
        raise ValueError("Intrinsic and Optopatch tests are not applicable to LFP-only recordings")
    check_cancel(cancel)
    check_source(row)
    branch = "characterization" if kind == "intrinsic" else "optopatch"
    with h5py.File(row["path"], "r") as handle:
        if handle.attrs.get("schema_version") not in SUPPORTED_SCHEMAS:
            raise ValueError("Select a saved infusion intermediate")
        cell = handle.get(f"cells/{row['raw_cell_id']}")
        if cell is None:
            raise ValueError("Selected raw cell is absent; reload the dataset")

        def read(parent, name):
            check_cancel(cancel)
            return _read_node(parent[name]) if parent is not None and name in parent else {}

        metadata = read(cell, "metadata")
        node = cell.get(branch)
        details = {name: read(node, name) for name in ("QC_decisions", "classification", "skip_reason")}
        recordings = {}
        if node is not None and "recordings" in node:
            for name in node["recordings"]:
                recordings[name] = read(node["recordings"], name)
        properties = {}
        if kind == "intrinsic":
            for name in ("characterization", "membrane_resistance", "resistance_analysis", "membrane_analysis"):
                properties[name] = read(cell.get("intrinsic_properties"), name)
    check_cancel(cancel)
    check_source(row)
    return dict(source=dict(row), kind=kind, metadata=metadata, recordings=recordings,
                properties=properties, **details)


def saved_value(value):
    if value is None or (isinstance(value, dict) and not value):
        return "Not saved"
    if isinstance(value, (bool, np.bool_)):
        return "Yes" if value else "No"
    if isinstance(value, (float, np.floating)):
        return f"{value:.5g}" if np.isfinite(value) else "Unavailable (nonfinite)"
    if isinstance(value, (list, tuple, np.ndarray)):
        return ", ".join(saved_value(v) for v in np.asarray(value).ravel()) or "None"
    return str(value) if str(value) else "None"


def sweep_review(data, recording, sweep):
    key = f"{recording}__{sweep}"
    if data["kind"] == "intrinsic":
        resistance = data["properties"].get("membrane_resistance", {})
        result = resistance.get("per_sweep_results", {}).get(key, {})
        decision = resistance.get("QC_decisions", {}).get(key,
            data["metadata"].get("QC_decisions", {}).get("resistance", {}).get(key, result.get("QC_decision", {})))
    else:
        decision = data["QC_decisions"].get(key, {})
    status = "not saved" if "accepted" not in decision else "accepted" if decision["accepted"] else "rejected"
    return f"Saved sweep QC: {status}" + (f" — {decision['reason']}" if decision.get("reason") else "")


def test_summary(data, recording=None, sweep=None):
    """Present stored metrics and decisions, including unavailable older fields."""
    meta, row = data["metadata"], data["source"]
    lines = [f"Mouse {row['mouse_id']} / raw cell {row['raw_cell_id']} | Saved results only",
             f"Source: {row['path']}"]
    if sweep:
        lines.append(sweep_review(data, recording, sweep))

    def fields(values, definitions):
        for key, label in definitions:
            lines.append(f"{label}: {saved_value(values.get(key))}")

    fields(meta, (("initial_cell_type", "Initial cell type"), ("cell_type", "Saved cell type")))
    key = f"{recording}__{sweep}"
    if data["kind"] == "intrinsic":
        character = data["properties"].get("characterization", {})
        resistance = data["properties"].get("membrane_resistance", {})
        fields(resistance, (("mean_MOhm", "Membrane resistance (MOhm)"), ("method", "Resistance method"),
            ("valid_level_count", "Valid resistance levels"), ("expected_level_count", "Expected levels"),
            ("missing_levels_pA", "Missing resistance levels (pA)"),
            ("accepted_sweep_count", "Accepted resistance sweeps"),
            ("rejected_sweep_count", "Rejected resistance sweeps")))
        lines.append("The preceding membrane-resistance field is the legacy full-step estimate.")
        timed = data["properties"].get("resistance_analysis", {})
        fields(timed.get("summary", {}), (("series_MOhm", "Series resistance (MOhm)"),
            ("total_MOhm", "Total resistance (MOhm)"), ("membrane_MOhm", "Membrane resistance: total minus series (MOhm)")))
        if timed.get("parameters"):
            fields(timed["parameters"], (
                ("baseline_s", "Resistance baseline window (s)"),
                ("series_delay_s", "Series resistance delay from onset (s)"),
                ("total_start_s", "Total resistance start from onset (s)"),
                ("total_end_s", "Total resistance end from onset (s)")))
        timed_mem = data["properties"].get("membrane_analysis", {})
        fields(timed_mem.get("summary", {}), (("tau_ms", "Membrane time constant τ (ms)"),
            ("capacitance_pF", "Membrane capacitance Cm (pF)")))
        if timed_mem.get("parameters"):
            fields(timed_mem["parameters"], (
                ("fit_delay_s", "Membrane τ fit delay (s)"),
                ("fit_max_s", "Membrane τ fit max window (s)"),
                ("min_r_squared", "Membrane τ min R²")))
        if not timed and not timed_mem:
            lines.append("Use the Passive membrane properties tab to calculate missing results or reanalyze saved traces.")
        per_rec = character.get("per_recording", {})
        active_char = per_rec[recording] if recording and recording in per_rec else character
        if recording and recording in per_rec:
            lines.append(f"Selected characterization recording: {recording} (independent session — not averaged across recordings)")
        fields(active_char.get("resting_Vm", {}), (("value_mV", "Resting Vm (mV)"),))
        fields(active_char.get("sag", {}), (
            ("value_mV", "Sag (mV)"),
            ("sag_amplitude_mV", "Sag amplitude |Sag| (mV)"),
            ("peak_window_s", "Sag trough window from onset (s)"),
            ("steady_window_s", "Sag steady-state window from onset (s)")))
        fields(active_char.get("step_rheobase", {}), (("Rheobase_pA", "Step rheobase (pA)"),
            ("confirmation_current_pA", "Confirmation current (pA)"), ("reason", "Step rheobase reason")))
        fields(active_char.get("rheobase_AP_properties", {}), (
            ("threshold_vm_mV_mean", "Mean AP threshold at step rheobase (mV)"),
            ("threshold_vm_mV_valid_count", "Valid threshold count"),
            ("trough_vm_mV_mean", "Mean AP trough at step rheobase (mV)"),
            ("trough_vm_mV_valid_count", "Valid trough count"),
            ("amplitude_mV_mean", "Mean AP amplitude at step rheobase (mV)"),
            ("amplitude_mV_valid_count", "Valid amplitude count"),
            ("halfwidth_ms_mean", "Mean AP half-width at step rheobase (ms)"),
            ("halfwidth_ms_valid_count", "Valid half-width count"),
            ("detected_ap_count", "Detected AP count"), ("sweep_count", "AP sweep count"), ("reason", "AP reason")))
        if len(per_rec) > 1:
            lines.append("\nAll characterization recordings in this cell (independent per recording):")
            for rec_id, rec_char in per_rec.items():
                r_ap = rec_char.get("rheobase_AP_properties", {})
                lines.append(
                    f"  [{rec_id}] Rheobase: {saved_value(rec_char.get('step_rheobase', {}).get('Rheobase_pA'))} pA | "
                    f"Threshold: {saved_value(r_ap.get('threshold_vm_mV_mean'))} mV | "
                    f"Trough: {saved_value(r_ap.get('trough_vm_mV_mean'))} mV | "
                    f"Amplitude: {saved_value(r_ap.get('amplitude_mV_mean'))} mV | "
                    f"1/2 width: {saved_value(r_ap.get('halfwidth_ms_mean'))} ms | "
                    f"Resting Vm: {saved_value(rec_char.get('resting_Vm', {}).get('value_mV'))} mV | "
                    f"Sag: {saved_value(rec_char.get('sag', {}).get('value_mV'))} mV "
                    f"(|Sag|: {saved_value(rec_char.get('sag', {}).get('sag_amplitude_mV'))} mV)"
                )
        params = character.get("parameters", {})
        if "dvdt_threshold_mV_ms" in params:
            fields(params, (("dvdt_threshold_mV_ms", "Saved characterization dV/dt threshold (mV/ms)"),))
        if "ap_trough_window_ms" in params:
            fields(params, (("ap_trough_window_ms", "Saved AP trough search window after peak (ms)"),))
        if "peak_height_mV" in params or "dvdt_threshold_mV_ms" not in params:
            fields(params, (("peak_height_mV", "Saved characterization peak height (mV)"),))
        if sweep:
            lines.append(f"\nSelected: {recording} / {sweep}")
            result = resistance.get("per_sweep_results", {}).get(key, {})
            decision = resistance.get("QC_decisions", {}).get(key,
                meta.get("QC_decisions", {}).get("resistance", {}).get(key, result.get("QC_decision", {})))
            fields(result, (("accepted", "Included in saved resistance"), ("resistance_MOhm", "Sweep resistance (MOhm)"),
                ("exclusion_reason", "Resistance exclusion reason")))
            fields(decision, (("accepted", "Saved sweep QC accepted"), ("reason", "Saved sweep QC reason")))
            fi_entry = character.get("F_I_curve", {}).get(key, {})
            fields(fi_entry, (("current_pA", "Step current (pA)"),
                ("spike_count", "Saved AP count"), ("rate_Hz", "Saved firing rate (Hz)"),
                ("threshold_vm_mV_mean", "Sweep mean AP threshold (mV)"),
                ("trough_vm_mV_mean", "Sweep mean AP trough (mV)"),
                ("amplitude_mV_mean", "Sweep mean AP amplitude (mV)"),
                ("halfwidth_ms_mean", "Sweep mean AP half-width (ms)")))
            if "dvdt_threshold_mV_ms" in fi_entry:
                fields(fi_entry, (("dvdt_threshold_mV_ms", "Sweep dV/dt threshold (mV/ms)"),))
            mem_sweep = timed_mem.get("per_sweep_results", {}).get(key, {})
            fields(mem_sweep, (("tau_ms", "Sweep τm (ms)"), ("capacitance_pF", "Sweep Cm (pF)"),
                               ("r_squared", "Sweep τ fit R²")))
    else:
        classification = data["classification"]
        fields(classification, (("genotype", "Genotype"), ("genotype_eligibility", "Genotype eligibility"),
            ("ttl_threshold_V", "Saved TTL threshold (V)"), ("delta_threshold_mV", "Saved response threshold (mV)"),
            ("status", "Classification status"), ("proposed_type", "Proposed cell type"),
            ("final_type", "Confirmed cell type"), ("human_confirmed", "Human confirmed"),
            ("override", "Manual override"), ("review_reason", "Review / override reason")))
        lines.append(f"Skip reason: {saved_value(data['skip_reason'])}")
        if recording:
            lines.append(f"\nSelected recording: {recording}")
            fields(classification.get("per_recording", {}).get(recording, {}), (
                ("on_mean_mV", "Saved mean ON Vm (mV)"), ("off_mean_mV", "Saved mean OFF Vm (mV)"),
                ("delta_mV", "Saved ON minus OFF (mV)"), ("on_sample_count", "ON sample count"),
                ("off_sample_count", "OFF sample count"), ("proposed_type", "Recording proposal"),
                ("accepted_sweeps", "Included sweeps"), ("reason", "Recording reason")))
        if sweep:
            lines.append(f"Selected sweep: {sweep}")
            fields(data["QC_decisions"].get(key, {}), (("accepted", "Saved sweep QC accepted"),
                ("reason", "Saved sweep QC reason")))
    if not data["recordings"]:
        lines.append("\nNo saved test recordings. Available summary values are shown above.")
    return "\n".join(lines)


def saved_test_figure(data, recording=None, sweep=None, view="sweep"):
    """Native sweep panels or unaveraged saved F-I points; retain all samples."""
    fig = Figure(figsize=(10, 5), constrained_layout=True)
    row = data["source"]
    heading = "Intrinsic properties" if data["kind"] == "intrinsic" else "Optopatch"
    fig.suptitle(f"{row['mouse_id']} / raw cell {row['raw_cell_id']} — {heading}", fontsize=11)
    if view == "overlay":
        axes = fig.subplots(2, 1, sharex=True)
        count = 0
        for recording_id, record in data["recordings"].items():
            for sweep_id, entry in record.get("sweeps", {}).items():
                fs = float(entry.get("sampling_rate_hz", np.nan))
                if not np.isfinite(fs) or fs <= 0:
                    raise ValueError(f"Invalid saved sampling rate: {recording_id} / {sweep_id}")
                review = sweep_review(data, recording_id, sweep_id)
                label = f"{recording_id} / {sweep_id} | {review.replace('Saved sweep QC: ', '')}"
                style = "--" if "rejected" in review else "-"
                color = f"C{count % 10}"
                for ax, field in zip(axes, ("vm_mV", "current_pA")):
                    if field not in entry:
                        continue
                    values = np.asarray(entry[field], float)
                    if values.ndim != 1:
                        raise ValueError(f"Saved {field} is not one-dimensional")
                    artist, = ax.plot(np.arange(len(values))/fs, values, style, color=color,
                                      linewidth=.6, alpha=.75, label=label)
                    artist.get_path().should_simplify = False
                count += 1
        axes[0].set(ylabel="Vm (mV)", title=f"All {count} saved characterization sweeps; rejected sweeps dashed")
        axes[1].set(ylabel="Injected current (pA)", xlabel="Time from each sweep start (s)")
        if count:
            axes[0].legend(fontsize=6, ncols=2, loc="upper left", bbox_to_anchor=(1.01, 1))
        else:
            axes[0].text(.5, .5, "No saved characterization sweeps", transform=axes[0].transAxes, ha="center")
        return fig
    if view == "fi":
        char_prop = data["properties"].get("characterization", {})
        fi_map = char_prop.get("F_I_curve", {})
        per_rec = char_prop.get("per_recording", {})
        rec_ids = list(data.get("recordings", {}).keys()) or list(per_rec.keys())
        if len(rec_ids) > 1:
            axes = np.atleast_1d(fig.subplots(len(rec_ids), 1, sharex=True, sharey=True))
            for ax, rec_id in zip(axes, rec_ids):
                rec_fi = per_rec.get(rec_id, {}).get("F_I_curve")
                if rec_fi is None:
                    prefix = f"{rec_id}__"
                    rec_fi = {k: v for k, v in fi_map.items() if k.startswith(prefix)}
                points = [(r.get("current_pA", np.nan), r.get("rate_Hz", np.nan)) for r in rec_fi.values()]
                points = np.asarray(points, dtype=float).reshape(-1, 2)
                points = points[np.isfinite(points).all(axis=1)]
                points = points[(points[:, 0] >= -200.) & (points[:, 0] <= 200.)]
                if len(points):
                    ax.scatter(points[:, 0], points[:, 1], color="black", s=18)
                else:
                    ax.text(.5, .5, "No saved F–I values in -200 to +200 pA", ha="center", transform=ax.transAxes)
                ax.set_xlim(-210., 210.)
                ax.set(ylabel="Saved firing rate (Hz)",
                       title=f"{rec_id} — Saved F–I curve (-200 to +200 pA)")
            axes[-1].set_xlabel("Step current (pA)")
            return fig
        ax = fig.subplots()
        rows = fi_map.values()
        points = [(r.get("current_pA", np.nan), r.get("rate_Hz", np.nan)) for r in rows]
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        points = points[(points[:, 0] >= -200.) & (points[:, 0] <= 200.)]
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], color="black", s=18)
        else:
            ax.text(.5, .5, "No saved F–I values", ha="center", transform=ax.transAxes)
        ax.set_xlim(-210., 210.)
        ax.set(xlabel="Step current (pA)", ylabel="Saved firing rate (Hz)",
               title="All saved characterization sweeps (-200 to +200 pA) — no averaging or recalculation")
        return fig
    entry = data["recordings"].get(recording, {}).get("sweeps", {}).get(sweep)
    if entry is None:
        ax = fig.subplots()
        ax.axis("off")
        message = "No saved test sweep"
        if data["kind"] == "optopatch" and data["skip_reason"]:
            message += f"\nSkipped: {data['skip_reason']}"
        ax.text(.5, .5, message, ha="center", va="center", transform=ax.transAxes)
        return fig
    fs = float(entry.get("sampling_rate_hz", np.nan))
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Saved test sweep has no valid sampling rate")
    axes = fig.subplots(2, 1, sharex=True)
    intrinsic = data["kind"] == "intrinsic"
    stimulus = entry.get("current_pA") if intrinsic else entry.get("optical_stimulation", {}).get("voltage_V")
    for ax, values, label in zip(axes, (entry.get("vm_mV"), stimulus),
            ("Vm (mV)", "Injected current (pA)" if intrinsic else "Measured optical TTL (V)")):
        ax.set_ylabel(label)
        if values is None:
            ax.text(.5, .5, f"{label} not saved", ha="center", transform=ax.transAxes)
            continue
        values = np.asarray(values)
        if values.ndim != 1:
            raise ValueError(f"Saved {label} is not a one-dimensional trace")
        artist, = ax.plot(np.arange(len(values)) / fs, values, color="black", linewidth=.6)
        artist.get_path().should_simplify = False
    axes[0].set_title(f"{recording} / {sweep}\n{sweep_review(data, recording, sweep)}", fontsize=10)
    axes[-1].set_xlabel("Time from sweep start (s)")
    if intrinsic:
        full_key = f"{recording}__{sweep}"
        saved = data["properties"].get("membrane_resistance", {}).get("per_sweep_results", {}).get(
            full_key, {})
        injection = np.asarray(saved.get("injection_samples", []), float) / fs
        if injection.size != 2:
            injection = np.asarray(entry.get("injection_window_s", []), float)
        for bounds, label, color in ((injection, "Saved injection window", "tab:orange"),
                (np.asarray(saved.get("baseline_samples", []), float) / fs, "Saved baseline window", "tab:blue")):
            if bounds.size == 2 and np.isfinite(bounds).all() and bounds[1] > bounds[0]:
                for ax in axes:
                    ax.axvspan(*bounds, color=color, alpha=.12, label=label)
        timed = data["properties"].get("resistance_analysis", {}).get("per_sweep_results", {}).get(full_key, {})
        if "total_samples" in timed:
            axes[0].axvspan(*(np.asarray(timed["total_samples"])/fs), color="green", alpha=.15, label="Total resistance window")
        if "series_time_s" in timed:
            axes[0].plot([timed["series_time_s"]], [timed["series_voltage_mV"]], "mo", label="Series resistance sample")
        timed_mem = data["properties"].get("membrane_analysis", {}).get("per_sweep_results", {}).get(full_key, {})
        if "fit_sample_indices" in timed_mem:
            axes[0].axvspan(*(np.asarray(timed_mem["fit_sample_indices"])/fs), color="orange", alpha=.15, label="Saved τ fit window")
        if timed_mem.get("accepted"):
            from .infusion_membrane import _exp_decay
            n_fit = int(timed_mem.get("fit_samples", 0))
            t_fit = (timed_mem["fit_sample_indices"][0] + np.arange(n_fit)) / fs
            v_fit = _exp_decay(np.arange(n_fit)/fs, timed_mem["fit_v_ss_mV"], timed_mem["fit_amplitude_mV"], timed_mem["fit_tau_s"])
            fit_line, = axes[0].plot(t_fit, v_fit, color="tab:orange", linewidth=1.2, label=f"Saved τ fit ({timed_mem['tau_ms']:.1f} ms)")
            fit_line.get_path().should_simplify = False
        char_prop = data["properties"].get("characterization", {})
        sag_info = char_prop.get("per_recording", {}).get(recording, {}).get("sag", char_prop.get("sag", {}))
        if sag_info.get("sweep_key") in {full_key, sweep}:
            p_bounds = np.asarray(sag_info.get("peak_samples", []), float) / fs
            s_bounds = np.asarray(sag_info.get("steady_samples", []), float) / fs
            if p_bounds.size == 2 and np.isfinite(p_bounds).all() and p_bounds[1] > p_bounds[0]:
                axes[0].axvspan(*p_bounds, color="tab:purple", alpha=.15, label="Saved sag trough window")
            if s_bounds.size == 2 and np.isfinite(s_bounds).all() and s_bounds[1] > s_bounds[0]:
                axes[0].axvspan(*s_bounds, color="tab:cyan", alpha=.15, label="Saved sag steady window")
            if np.isfinite(sag_info.get("trough_time_s", np.nan)) and np.isfinite(sag_info.get("trough_vm_mV", np.nan)):
                axes[0].plot([sag_info["trough_time_s"]], [sag_info["trough_vm_mV"]], "cd",
                             markersize=5, label="Saved sag trough (cyan diamond)")
        fi_entry = char_prop.get("F_I_curve", {}).get(full_key, {})
        p_times = np.asarray(fi_entry.get("peak_times_s", []), float)
        p_vms = np.asarray(fi_entry.get("peak_vm_mV", []), float)
        if len(p_times) and len(p_times) == len(p_vms):
            axes[0].plot(p_times, p_vms, "ro", markersize=4, label="Saved detected AP peaks (red circle)")
        t_times = np.asarray(fi_entry.get("threshold_times_s", []), float)
        t_vms = np.asarray(fi_entry.get("threshold_vm_mV", []), float)
        if len(t_times) and len(t_times) == len(t_vms):
            axes[0].plot(t_times, t_vms, "^", color="#ffd166", markeredgecolor="black",
                         markersize=5, label="Saved AP thresholds dV/dt (yellow triangle)")
        tr_times = np.asarray(fi_entry.get("trough_times_s", []), float)
        tr_vms = np.asarray(fi_entry.get("trough_vm_mV", []), float)
        if len(tr_times) and len(tr_times) == len(tr_vms):
            axes[0].plot(tr_times, tr_vms, "v", color="#52b788", markeredgecolor="black",
                         markersize=5, label="Saved AP troughs (green triangle)")
        if axes[0].patches or len(axes[0].lines) > 1:
            axes[0].legend(fontsize=8, loc="upper right")
    return fig

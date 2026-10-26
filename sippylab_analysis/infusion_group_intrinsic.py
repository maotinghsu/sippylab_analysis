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
            for name in ("characterization", "membrane_resistance", "resistance_analysis"):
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
        fields(resistance, (("mean_MOhm", "Legacy full-step resistance (MOhm)"), ("method", "Resistance method"),
            ("valid_level_count", "Valid resistance levels"), ("expected_level_count", "Expected levels"),
            ("missing_levels_pA", "Missing resistance levels (pA)"),
            ("accepted_sweep_count", "Accepted resistance sweeps"),
            ("rejected_sweep_count", "Rejected resistance sweeps")))
        lines.append("Protocol resistance measurements use the onset-relative windows below.")
        timed = data["properties"].get("resistance_analysis", {})
        fields(timed.get("summary", {}), (("series_MOhm", "Series resistance (MOhm)"),
            ("total_MOhm", "Total resistance (MOhm)"), ("membrane_MOhm", "Membrane resistance: total minus series (MOhm)")))
        if not timed:
            lines.append("Use the Resistance analysis tab to calculate missing results or reanalyze saved traces.")
        fields(character.get("resting_Vm", {}), (("value_mV", "Resting Vm (mV)"),))
        fields(character.get("sag", {}), (("value_mV", "Sag (mV)"),))
        fields(character.get("step_rheobase", {}), (("Rheobase_pA", "Step rheobase (pA)"),
            ("confirmation_current_pA", "Confirmation current (pA)"), ("reason", "Step rheobase reason")))
        fields(character.get("rheobase_AP_properties", {}), (
            ("amplitude_mV_mean", "Mean AP amplitude at step rheobase (mV)"),
            ("amplitude_mV_valid_count", "Valid amplitude count"),
            ("halfwidth_ms_mean", "Mean AP half-width at step rheobase (ms)"),
            ("halfwidth_ms_valid_count", "Valid half-width count"),
            ("detected_ap_count", "Detected AP count"), ("sweep_count", "AP sweep count"), ("reason", "AP reason")))
        fields(character.get("parameters", {}), (("peak_height_mV", "Saved characterization peak height (mV)"),))
        if sweep:
            lines.append(f"\nSelected: {recording} / {sweep}")
            result = resistance.get("per_sweep_results", {}).get(key, {})
            decision = resistance.get("QC_decisions", {}).get(key,
                meta.get("QC_decisions", {}).get("resistance", {}).get(key, result.get("QC_decision", {})))
            fields(result, (("accepted", "Included in saved resistance"), ("resistance_MOhm", "Sweep resistance (MOhm)"),
                ("exclusion_reason", "Resistance exclusion reason")))
            fields(decision, (("accepted", "Saved sweep QC accepted"), ("reason", "Saved sweep QC reason")))
            fields(character.get("F_I_curve", {}).get(key, {}), (("current_pA", "Step current (pA)"),
                ("spike_count", "Saved AP count"), ("rate_Hz", "Saved firing rate (Hz)")))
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
        ax = fig.subplots()
        rows = data["properties"].get("characterization", {}).get("F_I_curve", {}).values()
        points = [(r.get("current_pA", np.nan), r.get("rate_Hz", np.nan)) for r in rows]
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        points = points[np.isfinite(points).all(axis=1)]
        if len(points):
            ax.scatter(points[:, 0], points[:, 1], color="black", s=18)
        else:
            ax.text(.5, .5, "No saved F–I values", ha="center", transform=ax.transAxes)
        ax.set(xlabel="Step current (pA)", ylabel="Saved firing rate (Hz)",
               title="All saved characterization sweeps — no averaging or recalculation")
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
        saved = data["properties"].get("membrane_resistance", {}).get("per_sweep_results", {}).get(
            f"{recording}__{sweep}", {})
        injection = np.asarray(saved.get("injection_samples", []), float) / fs
        if injection.size != 2:
            injection = np.asarray(entry.get("injection_window_s", []), float)
        for bounds, label, color in ((injection, "Saved injection window", "tab:orange"),
                (np.asarray(saved.get("baseline_samples", []), float) / fs, "Saved baseline window", "tab:blue")):
            if bounds.size == 2 and np.isfinite(bounds).all() and bounds[1] > bounds[0]:
                for ax in axes:
                    ax.axvspan(*bounds, color=color, alpha=.12, label=label)
        timed = data["properties"].get("resistance_analysis", {}).get("per_sweep_results", {}).get(f"{recording}__{sweep}", {})
        if "total_samples" in timed:
            axes[0].axvspan(*(np.asarray(timed["total_samples"])/fs), color="green", alpha=.15, label="Total resistance window")
        if "series_time_s" in timed:
            axes[0].plot([timed["series_time_s"]], [timed["series_voltage_mV"]], "mo", label="Series resistance sample")
        if axes[0].patches:
            axes[0].legend(fontsize=8, loc="upper right")
    return fig

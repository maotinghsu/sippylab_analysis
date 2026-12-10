# AGENTS.md — sippylab_analysis

Authoritative instructions, domain rules, and schemas for coding agents working in `sippylab_pkg`. When documentation and executable code disagree, `sippylab_analysis/config.py` and active call sites win. Preserve established scientific behavior unless a requested change explicitly alters a domain rule.

---

## 1. Project Scope & Ownership Boundaries

`sippylab_analysis` analyzes in-vivo Go/NoGo electrophysiology, passive auditory responses (Whitenoise/Chords), drug-infusion electrophysiology, behavior, and cam0 DeepLabCut (DLC) video tracking. It combines WaveSurfer recordings, Bonsai/Harp state transitions and piezo traces, and DLC keypoints.

- **Authoritative checkout**: `C:\Agents\sippylab_pkg` (inside the `C:\Agents\` multi-agent workspace). Make analysis and GUI changes here only unless explicitly asked to touch another copy.
- **Sibling repositories (separate ownership boundaries — do not edit or sync unless requested)**:
  - `Pupil_whisker_tracking` (`whisker_dlc`): produces cleaned DLC tracking files and hosts the napari refinement launcher.
  - `gonogo_task` and `aud_response_task`: acquisition workflows producing session data consumed here.
- **Vendored code**: Treat `sippylab_analysis/pywavesurfer/` (BSD-3-Clause) as vendored; edit only for reader-specific bugs (e.g., WaveSurfer 1.0.2 version parsing). Load `.h5` files via `from sippylab_analysis import loadDataFile`.

---

## 2. Environments & Installation

- **Analysis / GUI environment**: `ephys_behavior_analysis` (or `sippylab_analysis` when created fresh from `environment.yaml`). **Never** run the analysis GUI inside the `DEEPLABCUT` environment or import DLC/GPU libraries into the analysis process.
- **DLC worker environment**: `DEEPLABCUT` (`C:\Users\maoting\anaconda3\envs\DEEPLABCUT\python.exe`), invoked only as an isolated subprocess for video tracking, outlier extraction, napari refinement, or model retraining.
- **Windows DLL initialization order**:
  - In `ephys_behavior_analysis`: initialize SciPy LAPACK before importing OpenCV/GUI modules (`run_gui.bat` and `run_gui.py` handle this automatically) to avoid native Windows crashes.
  - In `DEEPLABCUT` worker subprocesses: initialize `h5py` **before** importing `pandas` / PyTables (`HDFStore`), because `DEEPLABCUT` carries `h5py` (HDF5 2.0) alongside PyTables (HDF5 1.14) and reversed load order breaks `whisker_dlc.training` imports.
- **Editable install**:
  ```powershell
  conda activate ephys_behavior_analysis
  cd "C:\Agents\sippylab_pkg"
  pip install -e .
  ```
- **Headless vs GUI**: `PyQt5` and `pyqtgraph` are required at package import time (`sippylab_analysis.__init__`). Headless runs (`MPLBACKEND=Agg`, `QT_QPA_PLATFORM=offscreen`) support kinematics, alignment, ephys, LFP, plotting, and automated tests, but not interactive dialogs or napari.

---

## 3. Entry Points & Module Map

### Launchers & Top-Level Runners
Runner scripts execute top-level work and open dialogs; **never import them as library modules**. `run_gui.py` parses `#%%` cell boundaries in `run_intermediate_structure.py` and `run_analysis.py` — preserve cell ordering and keep GUI-editable parameters as simple top-level assignments.

- `run_gui.bat` / `run_gui.py`: Main launcher.
  - Interactive mode (`fixed_mode=None`) opens `ModeDialog` (`sippylab — analysis type`) and returns to `ModeDialog` cleanly via a per-window `QEventLoop` whenever an analysis window closes; closing/cancelling `ModeDialog` exits the app.
  - Direct CLI flags exit directly on close: `--gonogo` / `--wavesurfer`, `--infusion-video` / `--videos-only`, `--infusion-wavesurfer`, `--infusion-group`, and `--check-launcher`.
- `run_intermediate_structure.py`: Legacy Go/NoGo & passive auditory session ingestion into master HDF5 datasets.
- `run_analysis.py`: Legacy Go/NoGo, Whitenoise, Chords, movement, and intrinsic analysis pipeline.
- `run_video_tracking.py` & `run_video_refinement.py`: Standalone subprocess workers running strictly under `DEEPLABCUT`.

### Core Library (`sippylab_analysis/`)
- **Configuration & I/O**:
  - `config.py`: Single source of truth for sampling rates (`WS_FS = 20000`, `CAM0_FS = 200`, `CAM1_FS = 60`), gains (`VM_GAIN = 10`, `LFP_GAIN = 100`), state maps (`SOUND_PLAYED_STATES`, `UNWANTED_STATES`, `TONE_MAP`, `CHORD_MAP`), movement thresholds, and pupil parameters (`PUPIL_CLOSE_P = 0.5`, `PUPIL_AXIS_RATIO_THRESH = 0.80`).
  - `io_utils.py`, `bonsai_compat.py`, `bonsai_convert.py`: HDF5/DataFrame utilities and old/new Bonsai format normalization.
- **Go/NoGo, Passive Auditory, & General Ephys/Kinematics**:
  - `ephys_processing.py`: WaveSurfer unit scaling (`ws_channel_factors`), AP removal (`remove_aps_and_interpolate` dV/dt variant and `remove_aps_and_interpolate_legacy` peak-height variant), F-I/intrinsic analyzers, `datasortedbytime` (flat and `_v2`).
  - `behavior_alignment.py`: `align_gostate_behavior`, trial/whitenoise epochs, lick alignment, `normalize_epoch_data`.
  - `dlc_kinematics.py`, `pupil_face_analysis.py`, `pupil_face_qc.py`: Bodypart kinematics, pupil diameter + eye-closure + nictitating-membrane geometry rescue, movement onset detection, tone-window exclusion, and PyQtGraph 3-panel QC (`DLCQCRunner`).
  - `lfp_spectral.py`, `plotting.py`, `analysis_helpers.py`, `analysis_plotting.py`, `interactive_preview.py`: Filtering, spectral analysis, expertise classification (`classify_expertise`), figure saving (`save_figure_multi`), and GUI preview integration.
- **Standalone Video & DLC Management**:
  - `video_session.py`, `video_gui.py`: Standalone cam0 infusion session loader, Harp replay deduplication, baseline z-scoring, and 5-panel QC viewer.
  - `video_storage.py`: Stdlib-only local caching (`C:\DLC\VideoCache`), Windows extended-path (`\\?\`) handling, and recording folder parser (`parse_recording_info`).
  - `video_dlc.py`, `video_training.py`: Optional DLC probing (`find_spec`), model/iteration matching (`model_selection`, `tracking_matches_model`), temporary root config placement (`dlc_config_path`), and guarded iteration-advancing retraining.
- **Infusion + WaveSurfer Intermediate Workflow (`--infusion-wavesurfer`)**:
  - `infusion_gui.py`, `infusion_batch.py`, `infusion_reviews.py`: 7-stage multi-cell GUI, workbook import, and review queues.
  - `infusion_intrinsic.py`, `infusion_resistance.py`, `infusion_membrane.py`: Characterization step properties, Optopatch classification, ramp rheobase, protocol-timed resistance (`resistance_v1`), and membrane time constant/capacitance (`membrane_v1`).
  - `infusion_signals.py`, `infusion_alignment.py`, `infusion_trimming.py`, `infusion_trim_editor.py`, `infusion_saved_qc.py`, `infusion_dataset.py`: Logical-to-active WaveSurfer channel mapping, DO3/DO2 clock alignment, reversible per-signal QC exclusions (`analysis_view`), isolated reopened-file editing, and versioned HDF5 persistence (`infusion_intermediate_v4`).
- **Infusion Group Analysis Workflow (`--infusion-group`)**:
  - `infusion_group.py`, `infusion_group_gui.py`, `infusion_group_categories_gui.py`, `infusion_group_plots.py`: Category-based group analyzer (`infusion_group_v14`), dataset revision conflict checks, fixed-interval and moving-window summaries, and post-infusion recording intervals.
  - `infusion_group_membership.py`: Mouse/cell group exclusions (`GroupExclusions`), `DS = DMS + DLS` region pooling, first-trial LFP cohort selection, and 1st-characterization auto-exclusion (`FirstCharacterizationCriteria`).
  - `infusion_group_ap.py`, `infusion_group_power.py`, `infusion_group_movement.py`, `infusion_group_ramps.py`, `infusion_group_resistance.py`, `infusion_group_resistance_gui.py`, `infusion_group_intrinsic.py`: Per-recording AP removal, recorded-signal Hann PSD/power/heatmaps, reviewed whisker/face movement events & epochs, ramp rheobase & timepoint exclusions, passive membrane properties ($R_s, R_t, R_m, \tau_m, C_m$), and read-only intrinsic/Optopatch browsers.
  - `infusion_pupil_cleanup.py`, `infusion_pupil_comparison.py`, `infusion_pupil_pair.py`: Recording/revision-local pupil blink interpolation and within-mouse Cocaine − Saline pupil comparison.
  - `infusion_figure_gui.py`, `infusion_figure_interactive.py`, `infusion_figure_layout.py`, `infusion_illustrator.py`: Popup figure editor, interactive cell/mouse hover & click-to-pin inspection, persistent QSettings layouts, editable-text SVG export (`svg.fonttype='none'`), and native Windows Adobe Illustrator (`.ai`) COM export.

---

## 4. Shared Video, Pupil, & DeepLabCut Rules

1. **DLC is Optional for Analysis/Preview**:
   - GUI startup, saved HDF5/group previews, QC inspection, and reuse of completed cleaned tracking must work without `DEEPLABCUT`, a GPU, or local model files.
   - `video_dlc.py` probes the external interpreter only when tracking, refinement, labeling, or retraining is explicitly requested. Probe before opening ROI dialogs, closing QC, or creating output folders; reap timed-out/cancelled probes cleanly.
2. **Model & Iteration Matching (`video_dlc.py`)**:
   - Saved-tracking reuse compares project, iteration, shuffle, and snapshot against the selected model (`tracking_matches_model`), not just video identity or scorer strings.
   - Prefer matching runs, then newer runs; if only different-model tracking exists, default the GUI choice to new tracking and label saved iterations explicitly.
   - Release a prior training-failure fallback (`inference_model.json`) only when a newer live iteration has checkpoints for the selected shuffle.
   - Temporary inference/refinement configs must be placed in the real DLC project root (`dlc_config_path`) because DLC 3.0.0rc9's `read_config` rewrites `project_path` to the config file's parent directory.
3. **Folder Dose Parsing & Caching (`video_storage.py`)**:
   - Folder names follow `MouseID_TreatmentDose_YYYY-MM-DDTHH-MM-SS`.
   - Exactly 3 or 4 integer dose digits encode hundredths of mg/kg (`075` -> `0.75`, `150` -> `1.5`, `1000` -> `10`, `1500` -> `15`). Other numeric formats stay literal (`Cocaine15` -> `15`, `Cocaine7.50` -> `7.5`); undosed `Saline` is `0` mg/kg. Decode only folder inference, never manual GUI entries or saved metadata.
   - Standalone server videos are copied with SHA-256 verification to `C:\DLC\VideoCache\<Treatment>\<dose>mg_kg\<YYYY-MM-DD_MouseID>[_N]`. Infusion normal tracking reads original videos directly and stages to `VideoCache` only for requested refinement.
   - Use Windows extended paths (`\\?\` or `\\?\UNC\`) for verified copies, digest reads, DLC worker inference/filtering/cleanup outputs, and file enumeration (`Path.is_file()` can silently fail on paths >260 chars), while keeping `\\?\` prefixes out of saved source identities and published metadata.
4. **Pupil Likelihood (`0.50`) & Nictitating-Membrane Geometry Rescue**:
   - Bodyparts (8): `Pupil_up`, `Pupil_down`, `Pupil_left`, `Pupil_right`, `face_1`, `face_2`, `face_3`, `Whisker_1`. Only **`face_2`** is shown on QC video overlays alongside the 4 pupil points and `Whisker_1` (all 8 points are preserved on disk).
   - Default per-keypoint likelihood threshold is `PUPIL_CLOSE_P = 0.5` (`0.50`) and default axis-ratio threshold is `PUPIL_AXIS_RATIO_THRESH = 0.80`.
   - In `compute_pupil_diameter`, each pupil keypoint with frame-level `likelihood < p_thresh` has its `(x, y)` masked to `NaN` before computing `pupil_v` and `pupil_h` (3-point open-eye frames fall back to the valid axis; <3 valid points mark `eye_closed = True` and `diameter = NaN`).
   - When all 4 keypoints pass `p_thresh` and `min(pupil_h, pupil_v) / max(pupil_h, pupil_v) < axis_ratio_thresh`, `axis_mismatch = True` flags nictitating-membrane compression and `geometry_fix = True` rescues `diameter = max(pupil_v, pupil_h)`.
   - `run_video_tracking.py` calls `clean_dlc_tracking(..., mask_low_p_coords=False)` so in-bounds pupil `(x, y, likelihood)` coordinates survive in `cleaned.h5` and intermediate `.h5` files for live GUI threshold adjustments (`0.05`–`0.99`) without rerunning DLC.
5. **Refinement & Guarded Retraining (`run_video_refinement.py`, `video_training.py`)**:
   - `RefinementOptionsDialog` supports `uncertain` (low likelihood, default on pupil), `manual` (including `+ Mark frame`), `axis_mismatch`, `jump`, and `fitting`, with `pupil_only`, `p_bound`, and `extract_new`. Existing label folders preserve saved human points unless `extract_new` is explicitly selected.
   - **Label subset rule**: Human labels may intentionally cover a subset of extracted PNGs (e.g., 18 of 20 frames when closed-eye/occluded frames are left unlabeled). Validate readable `CollectedData` and unique existing image paths in the folder, never equality with total PNG count, and never fill missing rows with machine predictions.
   - **Guarded retraining (`video_training.py`)**: Never use DLC's unguarded `merge_datasets` wrapper (which silently refuses to advance the iteration when unrelated folders lack `CollectedData` and overwrites the current iteration). Always reserve a fresh unused iteration above live `config.yaml` and all dataset/model/evaluation directories, include only `video_sets` entries with saved `CollectedData`, verify merged row counts and coordinates before training, and atomically update live `config.yaml` only after training and evaluation succeed with new checkpoints.
6. **Camera Timestamps & Harp Replay Handling (`video_session.py`)**:
   - Require identical decoded AVI frame count, `VideoTimestamps_cam0.csv` row count, and DLC tracking row count.
   - Detect missing-frame gaps strictly from hardware `camera_timestamp_ns` (>1.5× median interval), never from jittery PC `host_elapsed_s` or `CameraPulses_cam0.csv` count differences.
   - If `VideoTimestamps_cam0.csv` omits `frame_index`, assign 0-based row ordinals in memory (do not treat ordinals as continuity proof). If `CameraPulses_cam0.csv` omits `pulse_index`, leave discontinuity counts unavailable (`None`/`NaN`), not zero.
   - **Harp CSV replay deduplication**: `PiezoTrace.csv` and `CameraPulses_cam0.csv` may contain replayed exact duplicate rows. `_read_harp_csv` skips later exact full-row duplicates only if the remaining clock is strictly increasing, preserving native values and recording `removed_duplicate_count`, `duplicate_csv_line_ranges`, and `source_csv_line` in `gap_QC`. Never apply row deduplication to video timestamp rows.

---

## 5. Infusion + WaveSurfer Intermediate Workflow (`--infusion-wavesurfer`)

This workflow is independent of `run_intermediate_structure.py` and `run_analysis.py`. It outputs `<output>/Infusion_Intermediate/<MouseID>/run_NNN/<MouseID>_infusion.h5` (schema `infusion_intermediate_v4`; `v1`–`v3` remain readable), `session_summary.csv` (all sessions), `intrinsic_summary.csv` (patched sessions only; header-only if none), `resistance_recordings.csv`, `membrane_recordings.csv`, and `complete.json` (written last).

### Stage-by-Stage GUI & Session Pairing
1. **Mouse Information**: Enter manually or import read-only from a recording workbook (`Information` sheet, asking which row to use and saving file/sheet/row provenance). Sheet `Brain Region` is only a Whole-cell default; session treatment/dose come from explicit video pairing, never globally from the sheet.
2. **Characterization**: Bulk-select characterization files across cells. Infer and numerically sort raw cell IDs from filenames (`MTH146_3_...` -> cell `3`); never renumber kept cells when another cell is rejected. Review native-rate continuous Vm/current, set cell type, AP `peak_height_mV` (default `-15 mV`), selected step, and per-cell Whole-cell region (LFP region is not required yet).
3. **Optopatch**: Auto-typing applies **only** to cells initially typed as `MSN` with confirmed positive genotype eligibility. For each file separately, using included sweeps and finite samples where `light_on = optical_ttl_V > 1.0` and `light_off = optical_ttl_V < 1.0` (exact `1.0 V` excluded):
   - `delta_mV = mean(vm_mV[light_on]) - mean(vm_mV[light_off])`
   - `delta_mV > 5.0 mV` (editable) proposes `D2`, otherwise `D1`.
   - All accepted files must agree (never pool by duration). Negative genotype proposes `Undetermined MSN`; unknown genotype, missing ON/OFF samples, or file disagreement requires manual resolution with a written reason. Explicit manual types (`CIN`, `FSI`, etc.) are preserved.
4. **Session Pairing & Unpatched LFP-Only Mode**:
   - **Patched (`vm_lfp`)**: Explicitly pair each single-sweep behavior HDF5 with its cam0 video folder, confirm session ID, treatment, dose, and per-cell **LFP region**, and explicitly mark PRE and POST ramps as `Recorded` or `Not recorded`.
   - **Unpatched (`lfp_only`)**: Added via `Add LFP-only recordings`, skipping characterization, Optopatch, Whole-cell region, cell type, and ramps. Stored under root `lfp_sessions/<session_id>` (supported in `v3` and `v4` via `LFP_ONLY_SCHEMAS`; rejected in `v1`/`v2`). Never fabricate Vm, cell IDs, or intrinsic properties.
   - **No-Pulse Linked Follow-Ups**: A patched sweep without measured DO2 pulses may explicitly link to an accepted pulse-bearing sweep of the same mouse/raw cell (during pairing or via `Save / reopen -> Link accepted follow-up`). It inherits the source's QC-valid `-60..0 s` pre-first-DO2 baseline statistics (`ddof=0`) and infusion clock (via WS run clocks or explicit offset) without increasing cell, LFP trial, or mouse `N`.
5. **Pre/Post Ramps**:
   - Independently optional (`Recorded` vs `Not recorded`). Missing tests store `status = "not_recorded"`, `mean_pA = NaN`, and zero counts (never `0 pA`), and never block session acceptance or group analysis.
   - Ramp rheobase is the **original measured current (pA)** at the first AP `dV/dt` threshold sample (default `20 mV/ms`, Savitzky–Golay 11-pt/poly3 at 20 kHz or ~0.55 ms scaled, `-15 mV` peak floor), **not** smoothed current, peak current, or holding-subtracted current. Do not mix with characterization step rheobase.

### Intrinsic & Passive Membrane Calculations (Characterization SquarePulse)
- **Step Rheobase & AP Properties (`infusion_intrinsic.py`)**:
  - Step rheobase requires APs (`peak >= peak_height_mV`, default `-15 mV`) at the candidate positive current step **AND** the next `+25 pA` step (no unconfirmed single-level fallback).
  - At rheobase, average all measurable APs equally across repeated sweeps: amplitude = `peak_mV - threshold_mV` (`20 mV/ms` threshold); half-width = linearly interpolated width at `threshold_mV + 0.5 * amplitude`.
- **Legacy Full-Step Membrane Resistance (`membrane_resistance`)**:
  - Uses full `500 ms` injection mean minus preceding `500 ms` baseline mean: `1000 * (injection_mean_mV - baseline_mean_mV) / current_step_pA` (nominal `25 pA` step assigned within `±5 pA` tolerance).
  - For MSN-family (`MSN`, `D1`, `D2`, `Undetermined MSN`), average accepted complete sweeps **within each nominal level first** (`-200` to `-25 pA` in `25 pA` steps), then weight valid levels equally. Non-MSN cells use the first accepted sweep at the selected step (`-200 pA` fallback).
- **Protocol-Timed Resistance (`infusion_resistance.py`, `method_version = "resistance_v1"`)**:
  - Stored under `cells/<raw_cell_id>/intrinsic_properties/resistance_analysis` with a SHA-256 `input_signature`.
  - Default `ResistanceParameters`: preceding `500 ms` baseline (`baseline_s = 0.5`), linearly interpolated voltage at `1 ms` after onset (`series_delay_s = 0.001`), and half-open steady-state window `200–500 ms` after onset (`total_start_s = 0.2`, `total_end_s = 0.5`), enforcing `0 < series_delay_s < total_start_s < total_end_s`.
  - Computes `series_MOhm`, `total_MOhm`, and `membrane_MOhm = total_MOhm - series_MOhm` using the identical accepted sweep set and MSN-family level-weighting rule so $R_m = R_t - R_s$ holds at sweep, level, recording, cell, and group levels.
- **Membrane Time Constant & Capacitance (`infusion_membrane.py`, `method_version = "membrane_v1"`)**:
  - Stored under `cells/<raw_cell_id>/intrinsic_properties/membrane_analysis` with SHA-256 `input_signature`.
  - Default `MembraneParameters`: single-exponential charging fit $V(t) = V_{ss} + A \cdot e^{-(t-t_0)/\tau}$ (`scipy.optimize.curve_fit` with log-slope fallback) from `fit_delay_s = 0.001` (1 ms past onset) to the peak hyperpolarization trough before sag rebound or `fit_max_window_s = 0.100` (100 ms), requiring $\ge 10$ samples and $R^2 \ge 0.90$ (`min_r2`).
  - Evaluates $C_m = 1000 \cdot \tau_m / R_m$ (pF) per sweep using that sweep's `resistance_v1` $R_m$, following the same MSN-family level-weighting and non-MSN selected-step rules.

### WaveSurfer Channels, Alignment, & Reversible QC Exclusions
- **Logical vs Hardware Channels (`infusion_signals.py`)**:
  - Logical channels (1-based): Ch1 = `Cell/Vm` (mV, optional in `lfp_only`), Ch2 = `LFP` (µV after unit-aware conversion), Ch3 = `Harp/DO3` sync (V), Ch4 = `Syringe/DO2` TTL (V).
  - Resolve active rows via recorded signal names and `IsAIChannelActive`, **never** by assuming DAQ terminal numbers equal array indices (e.g., real recordings map Ch 1/2/3/4 to DAQ terminals `0/2/19/17`).
- **Clock Alignment (`infusion_alignment.py`)**:
  - WaveSurfer sample 0 is session time 0. Fit `ws_s = slope * session_elapsed_s + offset` robustly (1 ms Huber scale) from chronologically matched complete DO3 pulses ($\ge 3$ pairs, $\ge 80\%$ accepted within $\le 5\text{ ms}$ at both edges, RMS $\le 2\text{ ms}$).
  - Authoritative infusion ON/OFF edges come from **measured WS channel 4 (DO2)**; DO2 CSV discrepancies $>5\text{ ms}$ require an explicit QC override note.
  - Camera timestamps map via composed `camera -> PC` and `DO3 PC -> WS` transforms without resampling onto a constant FPS grid. Harp piezo stays on native `harp_elapsed_s` mapped via DO3; **explicitly report the limitation** that DO3 CSV is PC-timestamped (no independent hardware Harp-to-WS clock calibration).
  - Behavior (`pupil_px`, `whisker_px`, `face_px`) and piezo (`voltage_v`) z-scores use finite samples in WS coverage **before the original first measured WS DO2 onset** (`ddof=0`).
- **Reversible Per-Signal QC Exclusions (`infusion_trimming.py`)**:
  - Half-open intervals `[start_s, end_s)` in WS seconds with scope: `vm` (default for patched), `lfp` (default for unpatched), `vm_lfp`, or `all` (masks Vm, LFP, pupil, whisker, face, and piezo).
  - Never delete samples, compress time, cut AVIs, or shift the first DO2 baseline anchor. Only `all`-scope exclusions recompute behavior/piezo baselines from remaining valid pre-first-DO2 samples. Mask frame-to-frame displacements crossing an excluded interval even between camera frames.
  - Downstream code must read masked data via `infusion_trimming.analysis_view(session)`. Reopened edits (`infusion_saved_qc.py`) save the entire mouse to a **new** `run_NNN` folder without mutating the source HDF5.

---

## 6. Infusion Group Analysis (`--infusion-group`)

Loads saved `v1`–`v5` intermediate HDF5s without rerunning DLC or mutating source files (`load_sessions_slice` selectively reads only selected sessions and required category nodes; `SessionAnalysisCache` caches sliced sessions, cleaned Vm, filtered LFP, raw Hann STFTs, and movement detections in `InfusionGroupWindow`, while `spectral_series` vectorizes STFT via chunked `np.fft.rfft`). Outputs save to `<output>/Infusion_Group/<Category>/run_NNN` (schema `infusion_group_v14`, general settings `setup_v5`, completion marker `complete.json` written last).

### Navigation, Cohort Selection, & Exclusions
- **4 Main Category Tabs** (use stable page IDs from `infusion_group_categories_gui.py`, never numeric tab indices):
  1. `QC`: `tracking` (Tracking / video + pupil blink cleanup), `ap` (AP removal), `movement_qc` (Movement detection QC), `movement_individual_qc` (Individual movement QC).
  2. `Movement-related analysis`: `pupil` (Pupil dynamics & Cocaine − Saline comparison), `movement_intervals` (Whisker / face intervals), `movement_groups` (Movement groups).
  3. `Infusion-aligned Vm/LFP analysis`: `intervals` (Vm / firing-rate intervals + Compare), `recording_intervals` (Post-infusion recording intervals), `vm` (Moving summaries / compare), `power` (Power / heatmaps), `sd` (PRE / POST SD).
  4. `Intrinsic property analysis`: `ramps` (Ramp rheobase), `resistance` (Passive membrane properties: $R_s, R_t, R_m, \tau_m, C_m$), `intrinsic` (Intrinsic properties), `optopatch` (Optopatch), `traces` (Vm / LFP preview).
- **Duplicate Revision Blocking**: Selecting multiple saved revisions of the same acquisition (`mouse/date/source_recording_id`) for an active category blocks analysis before worker launch or LFP ordering, highlighting all conflicting rows and source paths in the GUI. Group-only mouse/cell exclusions do not resolve duplicate-version conflicts.
- **Biological Units & First-Trial LFP Rule**:
  - **Whole-cell Vm & Ramps**: Unit is `mouse/date/raw_cell_id`. Repeats are averaged within each cell first, then cells are weighted equally across `treatment / dose / region / cell_type`. Adds derived region **`DS = DMS + DLS`** alongside `DMS` and `DLS`.
  - **LFP**: Unit is an individual infusion trial (`mouse/date/source_recording_id`). Resolves one LFP region per mouse (`RSP` canonicalized to `RSC`; conflicts block analysis); never splits by neuronal cell type and has no `DS` group. **Group LFP averages retain only the earliest selected infusion trial per `(mouse, treatment, dose)` across dates**, fixed *before* checking metric/QC eligibility (never substitute a later trial when the first trial fails coverage or event thresholds; later trials remain available in `Individual` views; linked follow-ups attach to their source trial). LFP group summaries are descriptive (mean ± SEM across retained mice, reporting both trial and mouse counts, with **no inferential p-values**).
  - **Behavioral Movement Rates & Whisker / Face Intervals**: Pool event counts and valid camera exposure within each mouse before equal mouse weighting. Under `Whisker / face intervals` (`movement_rates` / `build_movement_bin_groups`), `select_movement_interval_records` retains only the chronological first infusion recording per `(mouse_id, treatment)` (plus any linked follow-up of a selected primary recording), allowing the first recording when switching treatment in the same mouse (e.g., `Saline` → `Cocaine`) while excluding repeat infusions of an already-administered treatment.
- **Group Exclusions (`infusion_group_membership.py`)**:
  - Window-local (cleared on dataset reset, saved in `group_exclusions.json/csv` and HDF5, never persisted as global defaults).
  - Mouse exclusions omit the mouse from all group signals; cell exclusions (`mouse/date/raw_cell_id`) omit the cell from Vm and ramps only (preserving LFP and movement rates).
  - **1st-Characterization Auto-Exclusion (`FirstCharacterizationCriteria`)**: Optional read-only automatic cell exclusion from each cell's chronological first characterization recording (`clock_at_run_start` -> WS counter -> primary ID). Defaults: `min_ap_amplitude_mV = 25.0`, `max_ap_threshold_mV = -35.0`, `min_total_resistance_MOhm = 50.0`, `max_total_resistance_MOhm = 500.0` (missing/`NaN` fails enabled criteria; manual exclusions preserved).

### Signal Processing & Category Invariants
- **AP Removal (`infusion_group_ap.py`)**:
  - Runs on contiguous finite Vm segments: searches threshold crossing *before* detected upstroke (`10 mV/ms` + `1.5/2.5 ms` pad for CIN; `15 mV/ms` + `0.5/1.0 ms` pad for others; `2 ms` min separation; `5/5/20 ms` onset/peak/recovery limits), merges cuts, and linearly interpolates only between valid two-sided anchors (never bridging gaps). Persists per-recording overrides in `ap_recordings_v1` keyed by hashed source revision. Never AP-clean LFP.
- **Group LFP Filtering**:
  - Applied to LFP **voltage, SD, and movement-aligned traces only**: default editable `1–50 Hz` 4th-order zero-phase (`sosfiltfilt`) Butterworth per contiguous finite segment, masking `3 / low_cutoff_hz` seconds at **both** segment ends (`3 s` at `1 Hz`). Controls are synchronized bidirectionally between `Moving summaries / compare` (`vm`) and inline controls on `Intrinsic property analysis > Vm / LFP preview` (`traces`).
- **Fixed Intervals (`intervals`, `movement_intervals`) & Moving Summaries (`vm`)**:
  - Shared PRE/POST baseline periods (synchronized between `vm` and `power`) default to `PRE = -60..0 s` before first measured DO2 onset and `POST = 0..60 s` after final measured DO2 offset, requiring `80%` coverage of the full requested window.
  - **Fixed intervals**: Independently editable half-open bins (default `5 s`, `80%` coverage) anchored to first infusion onset across PRE, infusion, and POST. Vm bins compute AP-removed mean voltage and firing rate (`unique AP peaks / finite raw Vm seconds`; silent valid bins = `0`). Supports `Absolute values` and `Subtract recording PRE baseline` display/export modes, plus a `Compare` sub-tab (`intervals_compare`, `kind="bins_compare"`) overlaying any two compatible group or individual `mean` / `firing_rate` curves.
  - **Moving summaries (`vm`)**: Centered overlapping windows (default `10 s` width, `1 s` step, `80%` coverage, invalidated if crossing any signal QC exclusion) aligned to first infusion onset. Computes **voltage (`mean` and PRE-subtracted `mean_delta`) only** — 10-s moving delta firing rate was intentionally removed. Includes `Group`, `Individual`, and `Compare` tabs.
- **Post-Infusion Recording Intervals (`recording_intervals`)**:
  - Computes, plots (horizontal timeline), tabulates, and exports (`post_infusion_intervals.csv`) each patched cell recording's post-onset and post-infusion-end time spans and QC-retained finite Vm durations (including linked follow-up sessions on the infusion clock).
- **Power / PSD / Heatmaps (`infusion_group_power.py`)**:
  - **Always uses recorded Vm (with APs retained) and recorded LFP (without bandpass filtering)**; AP removal and LFP filter settings/failures must never alter spectral values or edge coverage.
  - Uses native-rate periodic Hann windows (default `2 s` window, `0.5 s` step = `75%` overlap, constant detrending, density scaling, no zero-padding, rejecting any window crossing an exclusion or gap) on a common `1 / window_s` frequency grid (`0.5 Hz`).
  - Retains absolute physical units (`mV²/Hz` and `mV²` for Vm; `µV²/Hz` and `µV²` with scientific `e` notation for LFP) — no spectral z-scores or PRE subtraction.
  - Unsmoothed power time courses (`power_series`) integrate each Hann periodogram independently over the editable time-course band (default `1–10 Hz`). PRE/POST comparisons use Welch-style averaging of eligible windows ($\ge 80\%$ sample and window coverage) over the comparison band (default `1–4 Hz`), with frequency-wise mean ± SEM (`ddof=1 / sqrt(N)` across Vm cells or retained LFP mice).
  - Heatmaps omit infusion TTL overlays/legends and auxiliary fraction/N panels; display bin width defaults to `1 Hz` ($\ge$ native spacing), with nonnegative linear color scales starting at `0`.
- **PRE / POST SD (`sd`)**:
  - Within-window population SD (`ddof=0`) of AP-removed Vm (`mV`) or filtered LFP (`µV`) over SD-specific editable PRE/POST windows (defaults `-60..0 s` and `0..60 s`). Averages complete recording-level pairs within units; never pools raw samples across recordings.
- **Movement Detection, Blink Cleanup, & Paired Pupil Comparison**:
  - **Whisker & Face Events (`infusion_group_movement.py`)**: Detected from saved pre-infusion-referenced displacement z-scores (defaults: threshold `3.0 z`, min separation `1.0 s`, quiet baseline `0.2 s` with mean `< 0.2 z`, epoch `-1..+2 s`, baseline `-1..-0.5 s`). Requires explicit per-recording, per-type QC approval. Movement events are grouped into **`PRE`** (full pre-infusion recording, `0` to first measured infusion onset) and either **`Entire POST`** (`POST`, full post-infusion recording from final infusion offset to session end) or **`Separate Early / Late POST`** (default; user-editable **`Early (0–1.5 min)`** and **`Late (1.5 min–end)`** after final infusion offset), plus optional linked `Later follow-up` recordings. Both Group and Individual event-aligned trace & heatmap figures plot each stage in its own separate subplot panel, while rate figures show stages along the X-axis. Movement comparisons compare each stage directly without `POST − PRE` difference panels. Group summaries require a default minimum of `5` events per unit/period (`MovementGroupParameters`; does not suppress short fixed-interval rates). Users can switch `Entire POST` vs. `Separate Early / Late POST`, edit Early/Late period windows (in-memory `reperiod_movement_records`), edit Vm/LFP pre-onset baseline (`epoch_baseline_start_s` to `epoch_baseline_end_s`, up to `0.0 s`; in-memory `rebaseline_movement_records`), and adjust the event-aligned pre/post onset window (`epoch_pre_s`, `epoch_post_s`; synchronized with `Movement detection QC` and rebuilding epochs from saved recordings when applied) in `Movement groups` without invalidating QC approval signatures. Event-aligned Vm/LFP traces interpolate complete native epochs onto a `1 kHz` group grid.
  - **Pupil Blink Cleanup (`infusion_pupil_cleanup.py`)**: In `QC > Tracking / video`, linearly interpolates native WS pupil samples (both `px` and saved `z`) across enabled blink intervals (default `100 ms` pre / `200 ms` post padding, max `1.0 s` anchor-to-anchor span). Never bridges camera gaps, `all`-scope exclusions, coverage bounds, or missing anchors, and never renormalizes the baseline. Persists per source revision.
  - **Within-Mouse Cocaine − Saline Pupil Comparison (`infusion_pupil_pair.py`)**: Under `Pupil dynamics > Cocaine − Saline`, pairs one cocaine and one saline recording with measured infusion onsets per mouse. Computes `cocaine_mean_z - saline_mean_z` in non-overlapping onset-anchored bins (default `1 s`, `80%` capped camera-frame exposure), then weights mice equally (mean ± SEM, per-bin `N`, no significance tests), exporting to `Infusion_Group/Pupil_Comparison/run_NNN`.
- **Ramps & Passive Membrane Properties (`Intrinsic property analysis`)**:
  - **Ramps (`infusion_group_ramps.py`)**: Averages all accepted finite saved sweep rheobases per side (editable minimum, default `3` per side), deduplicating source sweeps using native integer scalar JSON identities (never convert nanosecond timestamps to floats). Supports pre-analysis `Ramp group exclusions` (`Exclude PRE`, `Exclude POST`, `Exclude Following`; excluding original PRE removes dependent Following comparisons, while excluding POST leaves original PRE available for Following). Supports `Following` links/assignments (comparing later saved `POST` against original `PRE`, ignoring later `PRE`) and `Compare changes` (`POST - PRE` or `Following - PRE` across independent treatment groups via two-sided unadjusted Mann–Whitney U when $N \ge 2$ and groups share no cells).
  - **Passive Membrane Properties (`infusion_group_resistance.py`, page ID `"resistance"`)**: Analyzes $R_s$, $R_t$, $R_m = R_t - R_s$, $\tau_m$, and $C_m = 1000 \cdot \tau_m / R_m$ across assigned characterization periods (`PRE`, `POST`, `Following k`). Reuses compatible saved analyses (`origin = "saved"`), auto-calculates missing analyses from saved characterization sweeps (`origin = "calculated"`), or reanalyzes on demand (`origin = "reanalyzed"`). Supports user-selected independent (two-sided Mann–Whitney U) and paired (two-sided Wilcoxon signed-rank) comparisons, 2×3 group grids, sweep previews with $\tau_m$ exponential fit overlays, `infusion_group_v14` exports, and writing new enriched intermediate HDF5 revisions (`save_resistance_intermediates`).
- **Popup Figure Editor, Interactive Group Previews, & Exports (`infusion_figure_gui.py`, `infusion_figure_interactive.py`, `infusion_figure_layout.py`, `infusion_illustrator.py`)**:
  - All dock workspaces sit inside resizable vertical scroll areas. Native trace previews plot every sample with Matplotlib path simplification disabled (never downsample or envelope traces).
  - Figures open in non-modal popups with adjustable canvas inches, DPI, panel/colorbar boxes, titles, and legends persisted in `QSettings` (`figure_layouts_v1`) by figure family/structure. Disconnect Matplotlib callbacks before deleting Qt widgets and route toolbar Save through an explicit popup callback cleared on disposal.
  - **Interactive Unit Inspection & Group Legends**:
    - Group figures never render individual `Mouse ID` or `Cell ID` statically in legends, y-axis ticks, or inline plot text. Unit identities (`Mouse: <id> | Cell/Trial: <id> (<date>)`) are attached as non-HDF5 artist attributes via `infusion_figure_interactive.py` and revealed on cursor hover (with left-click pin/unpin) inside `FigurePopup`.
    - Multi-curve group overlays (`psd`, `moving_compare`, `bins_compare`) and **Movement-related group comparisons** (`movement_rate_compare`, `movement_trace_compare`, `movement_bins_compare`, and Pupil `Cocaine − Saline`) keep individual unit traces hidden by default (`Mean ± SEM` shown, with Y-axis scaled to `Mean ± SEM`) and expose a **"Show individual cell / mouse traces"** toggle in `FigurePopup` (initialized `True` for single-group plots and `False` for those multi-curve / comparison overlays). Single-group movement figures (`movement_trace`, `movement_rate`, `movement_bins`) keep individual cell / mouse traces visible and hoverable by default (`default_visible=True`) so hovering previews mouse/cell identity without toggling first.
    - Every group figure legend reports biological sample sizes (`n = X cells, Y mice`, `n = X trials, Y mice`, or `n = X mice`), while 2D spectral PSD heatmaps retain `ax.get_legend() is None` and report `(n = ...)` in their figure header.
  - **Within-Bin Two-Group Comparison Heatmaps & Per-Tab Time Periods**:
    - Trace and PSD comparison figures (`movement_trace_compare`, `movement_bins_compare`, `bins_compare`, `moving_compare`, `power_series_compare`, `psd_compare`, `fp_compare`, and group `pupil_pair_group`) draw a flush per-bin `p`-value heatmap strip (`jet_r`, `LogNorm(0.001, 1.0)`, `NaN` -> `1.0`) below the trace panel (created after main trace axes so `fig.axes[0..N-1]` remain trace panels) and a right-side vertical `p value` colorbar (`0.001`, `0.01`, `0.05` ticks, minor ticks off). Editable stat bin widths default to `0.05 s` (`movement_trace`), `5.0 s` (`movement_bins`, `bins`, `moving`, `power_series`, `fp`), and `1.0 Hz` (`psd`).
    - Every time-series analysis control panel (`movement_results`, `movement_rates`, `intervals`, `vm`, `power` synced with heatmap time range, `pupil`, `fp`) exposes `Time period` (`Full range`, `Start (s)`, `End (s)`) persisted under `setup_v5` (`display_settings["time_ranges"]` and `["compare_stat_bins"]`) that updates previews and comparison stats in memory without re-running HDF5 analysis.
  - **Clean Exports**: `save_exact_figure` wraps exports in `suspend_interactive_state(fig)` so transient hover highlights and floating/pinned tooltips are never baked into saved PNG/SVG/PDF/AI files. Default infusion sans-serif font is **Arial**. SVGs save with `svg.fonttype='none'` (live editable text) and embedded images. Optional native Adobe Illustrator (`*.ai`) saving (`save_ai=True`) uses Windows COM via `infusion_illustrator.py`, staging and verifying editable text before replacing destination files (never relabel a PDF as `.ai`).

---

## 7. Legacy Go/NoGo & Passive Auditory Workflow (`run_intermediate_structure.py` & `run_analysis.py`)

Preserve these hard-won rules whenever editing the Go/NoGo, Whitenoise, or Chords pipelines:

1. **Clock Alignment (THE Canonical Rule)**:
   - Every sweep has two clocks: **WaveSurfer clock** (`WS_FS = 20000`: Vm, LFP, analog lick trace, and `Wavesurfer` column in `Bonsai_StateTransitions`) and **Camera clock** (`CAM0_FS = 200` default grid: DLC pupil/whisker/face frames, indexed by `cam0_index` in `Bonsai_StateTransitions`).
   - Fit stored paired rows per sweep as `Wavesurfer = slope * cam0_index + offset` (`cam_fs = WS_FS / slope`). **Never force `slope = WS_FS / CAM0_FS` or `offset = 0`** (real sweeps can be ~100 Hz effective rate and offset by 2–9 seconds).
   - **Slice every event on the clock native to its trace**:
     - Camera-native trace (pupil/whisker/face) around a tone -> use `cam0_index` directly.
     - WaveSurfer-native trace (Vm/LFP) around a camera movement onset -> map frame via `ws = slope * cam_frame + offset` and thread the same fitted `cam_fs` and `offset` through `DLCQCRunner.analyze(..., offset=...)`, `analyze_dlc_sweep`, `filter_spontaneous_movements`, and `ws_indices_to_cam_frames(..., offset=...)`.
     - QC overlays (`_add_event_overlays`): pass explicit `clock='cam'` for DLC panels and `clock='ws'` for Vm/lick panels.
2. **WaveSurfer Channel Scaling (`ws_channel_factors`)**:
   - Recording generations differ: older files (e.g., MTH084–098) store `V` with `scale = 1.0` (requiring `×100` for mV and `×10000` for µV), whereas newer files (MTH103+) store `mV` with `scale = 0.01` or `0.1` (gain already folded in: `×1` for mV, `×1000` for µV).
   - Always call `ephys_processing.ws_channel_factors(file)` **before** `del file['header']` and pass the factors into `wsdata_reader` / `process_and_append_sweeps`.
3. **Bonsai State Filtering & Catch Trials**:
   - Call `normalize_bonsai_dataframe` (via `align_gostate_behavior`) to handle both old (`Id/ElapsedTime/Trial`, `CatchTrial`) and new (`gonogo_task`) Bonsai schemas.
   - Filter out non-trial `Lick` sensor state rows (`config.UNWANTED_STATES`) before trial grouping/indexing so `iloc`-based stimulus/outcome pairing is not corrupted.
   - **Catch trials (`CatchGo`, `CatchNoGo`, `CatchTrial`) play no sound**: build tone-exclusion anchors strictly from `config.SOUND_PLAYED_STATES` (`'Go'`, `'NoGo'`, `'Tone'`), while keeping catch trials in trial outcome tables and QC overlays.
   - Analog lick detection uses a default `0.1 s` (100 ms) refractory period to suppress piezo ring-down.
4. **Per-Cell Brain Regions & Independent Whole-Cell / LFP Routing**:
   - Every ingested row carries `Brain_Region_Schema = "whole_lfp_pair_v2"` (`[whole_region, lfp_region_or_null]`), canonicalizing `RSP` to `RSC`.
   - Step 3 selects one Whole-cell region and at most one compatible LFP region (`NONE` skips LFP). Output paths place recording type before brain region: `<date>/<Analysis>/Whole_cell/<region>` and `<date>/<Analysis>/LFP/<region>` (keep output filenames abbreviated to avoid Windows `MAX_PATH` limits on UNC shares).
   - Exclusions are independent: `EXCLUDE_MICE` / `EXCLUDE_CELLS` affect Whole-cell only; `LFP_EXCLUDE_MICE` affects LFP only.
5. **Statistical Units, Representative Figures, & GUI Previews**:
   - **Legacy Go/NoGo & Passive LFP statistical unit is the animal (`unit='animal'`)**: pool all eligible trials/recordings within an animal before computing the animal mean, SEM, and statistics, using raw baseline-subtracted `Sweep_ws_LFP` (µV, never AP-cleaned).
   - **Whole-cell statistical unit is the cell (`unit='cell'`)**, except when `Cell_type == 'All'` in passive/movement steps (which pools cells within each mouse to `unit='mouse'`). Drop cells where `classify_expertise(Group)` returns `'Other'`.
   - **Counterbalanced Go tone**: recovered per mouse from `Go` state rows in GoNoGo sweeps (`Sound ID 29/30` -> `config.TONE_MAP`, cached in `_GO_TONE_CACHE`), never from passive sweeps (`config.CHORD_MAP` IDs `2..9` are 8 real frequency bands).
   - **Representative figures (`unit='trial'`)**: plot raw trials + mean with **no SEM band** (and `N=1` group plots draw no SEM band). Representative characterization plots concatenate complete 2 s sweeps (after deduplicating byte-identical master rows) in continuous acquisition order; representative Optopatch concatenates records in continuous time.
   - **GUI figure previews (`run_gui.py`)**: Uses `Agg` backend + `MatplotlibPreviewPatch` with non-modal `QtFigureDialog` windows driven by a per-figure `QEventLoop` (never call `QDialog.exec_()`, and always save via `save_figure_multi(...)` before previewing). Keep literal `input()` prompts in runner cells so terminal mode and GUI `_INPUT_FORMS` stay synchronized (including randomized QC preview counts: blank=`5`, integer, or `ALL`).

---

## 8. Verification & Hygiene

Scale verification to the scope of your changes using synthetic fixtures in `tests/`:

```powershell
conda activate ephys_behavior_analysis
cd "C:\Agents\sippylab_pkg"
python -m compileall -q sippylab_analysis run_analysis.py run_intermediate_structure.py run_gui.py
python -c "import sippylab_analysis; print('import ok')"
python -m pytest
```

- **Workspace hygiene**: Keep `sippylab_pkg` clean after testing. Run `pytest` with temporary directories outside the package when practical, and delete untracked generated `.pytest*` or `.validation*` artifacts inside the repo root after verification.
- **Safety boundaries**: Never run full pipelines that overwrite experimental lab data, mutate saved intermediate HDF5s in place, launch unrequested GPU training, synchronize sibling repos, or push to remotes unless the user explicitly asks.

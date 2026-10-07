# sippylab_analysis

## Double-click GUI and standalone video analysis

Double-click **`run_gui.bat`**. It launches `run_gui.py` using the existing
`ephys_behavior_analysis` environment. If that environment is elsewhere, set
`SIPPYLAB_PYTHON` to its `python.exe`. Startup errors remain visible in the console.
The first screen offers **Videos only**, **Videos with WaveSurfer — infusion**,
**Infusion group analysis — saved intermediates**, or
**Previous intermediate / analysis workflows**. Direct launch flags are
`--videos-only`, `--infusion-wavesurfer`, `--infusion-group`, and `--wavesurfer` (previous workflow);
`--check-launcher` checks imports and exits.

## New infusion + WaveSurfer intermediate dataset

Choose **Videos with WaveSurfer — infusion** for the independent seven-stage
workflow. It keeps raw cell IDs, characterization/Optopatch, pre/post ramp
rheobase, native Harp piezo, and camera/DLC data on an audited WaveSurfer timebase.
MSN resistance averages within current level first, then across available levels
from −200 to −25 pA, using the full 500 ms injection and preceding 500 ms baseline.
The previous runners and their intermediate format are not changed.

Select characterization files for multiple cells together. The workflow reviews
all cells stage-by-stage: mouse metadata → characterization → Optopatch → explicit
session pairing → pre/post ramps → alignment/QC → save. Raw IDs come from filenames;
Whole-cell region is confirmed per cell, and LFP region is requested at pairing.
Optional recording-sheet import previews a chosen Information row without editing
the workbook. Optopatch typing checks genotype eligibility and per-file agreement,
with explicit final-type confirmation. Continue, Retry and Stop retain completed
reviews in the current window; closing QC pauses rather than accepts/rejects it.

PRE and POST ramps are **independently optional**. In Session pairing choose
**Not recorded** for each missing test. Only recorded ramps require QC; neither
test is needed to proceed with alignment, saving or group analysis. Missing
rheobase is saved as unavailable/NaN, never zero.

For **LFP-only recordings without a patch**, enter mouse information, go directly
to **Session pairing → Add LFP-only recordings**, and confirm video, treatment/dose
and LFP region. Then start **Alignment / QC** and save. No characterization,
Optopatch or ramps are needed. LFP/DO3/DO2 remain channels 2/3/4; channel 1 may be
disabled or unused. Cam0 video and Harp files remain required. Patched cells and
unpatched LFP sessions can coexist in the same mouse dataset; no fake Vm or cell
intrinsics are created. LFP-only QC offers LFP-only/all-signal exclusions.

Infusion QC now has **Edit exclusions**: multiple bad periods, default Vm-only
scope (or LFP-only/Vm+LFP/all signals), required reasons, a draggable selection and a
cursor-to-end shortcut. Apply, inspect the masked traces, then accept QC. Raw
data and time axes are preserved; affected behavior/piezo baselines are recomputed
from valid pre-first-infusion samples. Reopened HDF5 edits save the whole mouse
as a new numbered v4 run without retracking or overwriting the original. V1/v2/v3
remain readable. See the
[compact conversation handoff](CONVERSATION_HANDOFF.md) for project context.

New output: `<output>/Infusion_Intermediate/<MouseID>/run_001/<MouseID>_infusion.h5`,
with `session_summary.csv` for all sessions and `intrinsic_summary.csv` for patched
sessions (headers only if none). Reopening this HDF5 uses saved tracking/metrics and
does not rerun DLC. See [the workflow and complete HDF5 structure](INFUSION_WORKFLOW.md)
for steps, units, QC rules, limitations, and example validation.

## Infusion group analysis

Restart the GUI and choose **Infusion group analysis — saved intermediates**
(or `python run_gui.py --infusion-group`).

Select saved HDF5s in the shared dataset panel, then use these main tabs:

1. **QC:** tracking/video, AP removal, whisker/face detection and individual QC.
2. **Movement-related analysis:** pupil dynamics, editable 5-second whisker/face
   rates, and existing PRE/POST movement groups and event-triggered responses.
   Pupil dynamics uses saved pixels or z-scores without pupil event approvals.
3. **Infusion-aligned Vm/LFP analysis:** editable 5-second Vm/firing-rate intervals,
   existing moving summaries/Compare, power/heatmaps and independent PRE/POST SD.
   Set the LFP voltage band-pass in **Moving summaries** (default 1-50 Hz).
4. **Intrinsic property analysis:** ramps, saved intrinsic properties, Optopatch
   and native Vm/LFP previews. Ramp means include all accepted finite sweeps,
   with an editable minimum of 3 per side. Following recordings compare their
   saved POST with original PRE and remain separate from immediate POST.
   The Individual browser selects period, mouse, neuron and one sweep. Intrinsic
   properties also has **Preview / Save all sweeps** for a native-time overlay.

Each analysis category runs and saves independently. Movement QC cannot block
infusion or intrinsic analysis. Switching categories retains results and selections.
Vm units are cells; each LFP infusion recording remains a separate trial, with
one LFP region per mouse and descriptive trial means/SEM. Save this category
writes HDF5/CSV and optional PNG/SVG under
`<output>/Infusion_Group/<Category>/run_NNN` (schema `infusion_group_v12`).

Every LFP group average uses the earliest selected infusion trial per mouse,
treatment and dose across recording dates. Later trials remain available in
Individual; missing first-trial data never causes a substitution. Group PRE/POST
PSD shows mean ± SEM across Vm cells or retained LFP mice. Power / heatmaps →
Individual offers PRE/POST 1–4 Hz power (editable band), averaged PRE/POST PSD,
and PRE / immediate POST / later follow-up power for each linked follow-up.
Use Preview / Save figure to export these views. New results include frequency-wise
PSD mean/SEM/counts and an audit of the retained and excluded LFP trials.

Power / heatmaps uses recorded Vm with APs retained and recorded LFP without
additional bandpass filtering. Power time courses integrate each Hann spectral
window independently, with no moving average or PRE subtraction. Hann timing
remains editable (default 2 s / 0.5 s); PRE/POST comparisons average spectra in
the selected periods. Moving summaries retains voltage and firing rate, and
contains the LFP filter controls for voltage/SD/movement. Power CSVs preserve
raw-input provenance, window validity, cell/trial identities and mouse counts.

Use **Preview / Save figure** in each figure step to open a separate window.
Adjust figure width/height in inches, DPI, and individual panel/colorbar positions;
move titles and legends with the same editor. Drag step-panel headers and borders
to rearrange and resize the application. **Panels** restores hidden sections;
**Reset layout** restores defaults. Layouts are remembered between sessions and
used for batch exports. Popup saves support PNG, SVG and PDF. Tracking/video opens
its own synchronized popup with movable panels and a PNG snapshot button.

Numerical group analysis needs only saved HDF5s; video preview also needs the
matching original video. Saved v1/v2/v3/v4 infusion intermediates are supported.
For a no-syringe-pulse sweep from the same patched neuron, select its accepted
infusion sweep as the baseline reference in pairing, or use **Link accepted
follow-up** in Save / reopen for existing HDF5s. The group result shows PRE,
immediate POST and an editable later follow-up period without counting another
neuron or LFP trial. The previous intermediate format is separate.
See [detailed group-analysis definitions](INFUSION_WORKFLOW.md#group-analysis-of-saved-intermediates).

## Videos-only workflow

For Videos only, select a recording folder and an output parent folder, then click
**Analyze / reopen QC**. Only `*_cam0.avi` is analyzed. Results go under
`<output>/<Treatment>/<dose>mg_kg/<YYYY-MM-DD_MouseID>/`. Recording details are
inferred from the folder name and can be corrected before starting. For example,
`MTH144_Cocaine15_2026-09-10T10-56-55` saves under
`Cocaine/15mg_kg/2026-09-10_MTH144/`. Undosed Saline is explicitly `Saline/0mg_kg`.
A different recording on the same date for that mouse gets `_2`, `_3`, etc.;
reopening the same recording reuses its folder. A full decode verifies that video frames and
`VideoTimestamps_cam0.csv` rows match before analysis. Camera timestamps and pulse
counts diagnose acquisition gaps separately from host timestamp jitter.

Server recordings are first copied with SHA-256 verification into
`C:\DLC\VideoCache`, using the same treatment/dose/date-mouse hierarchy. Video
decoding, ROI selection, DLC inference/filtering, and QC playback use this local
copy. The original server identity is retained so existing tracking still matches.
The **Local video cache** field (or `SIPPYLAB_VIDEO_CACHE`) changes this root.
Copies remain available for reuse until **Clean local cache** is selected.
Cleanup closes QC, refuses active work or completed-but-unsaved tracking, and
checks durable results before deleting only that session's cached payloads.
Server originals, saved outputs, and training-project videos are retained.

Completed matching tracking is reused. Legacy matching H5 files can be selected
explicitly as **already cleaned** tracking. If tracking is missing, draw the pupil,
face, and whisker safe zones; a separate `DEEPLABCUT` process runs the existing
`Pupil_whisker_tracking` model, filtering, and cleanup. `WHISKER_DLC_*` configuration
overrides remain supported; `SIPPYLAB_DLC_PYTHON` overrides the worker interpreter.
The **Trained DLC config** field selects the current model's `config.yaml`;
its default follows `WHISKER_DLC_CONFIG`. Both interpreter paths are logged.
The batch file starts only the analysis GUI; it does not activate two environments
in one shell. The GUI starts a separate `DEEPLABCUT\python.exe` for each DLC job.
**New tracking / redraw ROIs** creates a new tracking run without overwriting old
results. Ordinary tracking never retrains the model.

**Refine tracking** in QC reuses raw predictions, checks/reuses existing extracted
labels, and opens the established napari-deeplabcut interface. Move visible points
to correct them; delete points only when they are occluded. Save the CollectedData
layer and close napari. The GUI then asks whether to merge, retrain, and evaluate.
You may save only a subset of the extracted frames (for example, 18 of 20).
Only saved label rows from this folder are used; unlabeled images stay on disk
and are not automatically filled from predictions. Missing images, duplicate
frame entries, and unreadable labels still stop the process.
Declining preserves labels and existing results; success reruns tracking and QC.
Refinement stores a durable video in the DLC project's `videos` folder and
registers it in `video_sets`, so later cache cleanup cannot invalidate training.
Retraining reserves a fresh iteration (28 after 27); it never reuses an existing
dataset/model/evaluation iteration, including a failed one. Other unfinished
folders are left untouched and omitted from this training run. Saved historical
labels and your selected folder's saved rows are merged and checked before training.
The log reports the new iteration and any skipped folders. Live `config.yaml`
advances only after training and evaluation succeed; it stays at the previous
iteration while the new model trains. If training fails or is cancelled,
`inference_model.json` retains the previous inference config for this session.
Copied model configs are supplied to DLC through temporary files in the real
project root: DLC's loader otherwise relocates the project to the copy's folder
and cannot find its trained shuffle. Saved snapshots remain intact. A failed
preparation can be retried from QC without rerunning tracking.

The QC has pupil diameter, whisker displacement, and face displacement across
the top; piezo and video below. Click traces, scrub, step frames, or play at a
selected speed. All traces use recorded session seconds. Video tracking dots and
infusion ON/OFF text follow the displayed frame. Red intervals show DO2 pulses;
grey pupil shading marks eye closures. A visible legend distinguishes yellow dashed
camera-gap boundaries (detected only from `camera_timestamp_ns`, never PC jitter) from the solid yellow line
showing the current video frame time. The overlay shows the four pupil points,
Whisker_1, and only **face_2**, which is the point used for the face trace; all eight
model points are retained in saved predictions. Switch between baseline z-scores and raw
units. Closing QC does not discard saved data.

Baseline z-scores use finite samples before the **first DO2 rising edge**, with
population standard deviation (`ddof=0`):

```python
z_scores = (pixel_values - baseline_mean) / baseline_std
```

Both mean and standard deviation come from the pre-infusion baseline, and those
fixed values normalize the entire recording. The readable implementation is
`baseline_z` in `sippylab_analysis/video_session.py`. Closed-eye pupil samples and movement
differences across acquisition gaps remain NaN. Piezo keeps native samples and
uses `harp_elapsed_s`, confirmed to share the video/DO2 session time zero. Missing
infusions, empty baseline, or zero baseline variance leave z-scores unavailable
while retaining raw data. This branch does not perform a new WaveSurfer alignment.

Each completed `analysis/run_001/` (then `run_002`, etc.) contains `frames.csv`, `piezo.csv`,
`infusions.csv`, `baseline.json`, `timing_qc.json`, and reproducibility parameters.
`tracking/run_001/` retains raw, filtered, and cleaned predictions plus model/ROI
provenance. `complete.json` marks successful runs; incomplete runs are not reused.
`latest_analysis.json` points to the most recent completed analysis. Detailed DLC
logs are in readable numbered folders under `requests/`. Legacy session folders
and UUID-named tracking remain discoverable without renaming. Cancel stops ongoing
copying/tracking/training; save and close napari to finish interactive refinement.
Saved completed runs survive cancellation.

Verification: run `python -m pytest tests/test_video_session.py tests/test_video_storage.py`. The optional
`tests/video_model_smoke.py --video <cam0.avi> --output <new-test-folder>` exercises
the real installed model on a 200-frame clip and saves a QC screenshot. This smoke
test uses no ROI restrictions and is not an analysis of the full source recording.
Use `--cache-root C:\DLC\VideoCache` to exercise the workstation cache and
`--config <trained-config.yaml>` if the model has moved. No real labels or models
are changed by the smoke test; refinement/training tests use isolated mocks.

## Existing electrophysiology package

A deduplicated Python package assembled from your five scripts. Every function
body was **lifted verbatim** from your real source files (`Individual_analysis_v2`,
`Intermediate_structure`, `Intermediate_structure_v2`) — the logic is unchanged.
Only imports, module placement, and the conflict patches below were edited.

It imports cleanly and compiles. It has **not** been run against your `.h5` data
(I don't have it), so do one verification pass on a known cell — see the bottom.

## Install (editable, so edits take effect immediately)

```
cd <folder containing setup.py>
pip install -e .
```
Then from anywhere: `import sippylab_analysis as sla`.
(Or skip install and `sys.path.insert(0, r"<folder>")` in your scripts.)

## Modules

| Module | Contents |
|---|---|
| `config.py` | All constants (sampling rates, gains, sound maps, thresholds). |
| `io_utils.py` | `decode_data`, `normalize_bonsai_dataframe`, `load_h5_to_dict`, `h5_dict_pd`, `merge_h5_files`, path/dialog helpers, `camera_sort_priority`. |
| `ephys_processing.py` | AP removal (two variants), `find_ap_peaks`, intrinsic analyzers, WaveSurfer sweep handling, both `datasortedbytime` variants. |
| `behavior_alignment.py` | `align_gostate_behavior` (now handles BOTH Bonsai formats), trial/whitenoise epochs, lick alignment, `normalize_epoch_data`. |
| `dlc_kinematics.py` | Whisker kinematics + movement detection. **(lifted from inline code — verify.)** |
| `lfp_spectral.py` | Bandpass, Welch PSD, FFT, band power. |
| `plotting.py` | `classify_expertise`, `get_mean_sem_n`, `safe_sem`, `dataplotting`. |
| `interactive_preview.py` | PyQtGraph QC viewers, intrinsic preview. |
| `pywavesurfer/` | Vendored WaveSurfer reader (BSD-3, Janelia). `loadDataFile` reads `.h5` acquisition files. |

## How the conflicts the audit found were resolved

These were **not** force-merged, because different callers depend on different
behavior. Both variants are kept so nothing silently changes:

- **`remove_aps_and_interpolate`** (3 versions) → kept TWO:
  - `remove_aps_and_interpolate` = the cell_type / dV/dt version (your "newer/better"
    one). Used by behavior normalization and `dataplotting`.
  - `remove_aps_and_interpolate_legacy` = the peak_height version. `Intrinsic_property_analyzer`
    is wired to this one, so your validated intrinsic results are unchanged.
- **`datasortedbytime`** (2 signatures) → `datasortedbytime` (flat, used in
  `process_behavior_and_ephys`) and `datasortedbytime_v2` (list-of-arrays, used in
  `align_gostate_behavior`). Each caller keeps its original behavior.
- **`align_gostate_behavior`** (old vs new Bonsai) → unified: it now calls
  `normalize_bonsai_dataframe` first, converting old headers (`Id/ElapsedTime/Trial`,
  `CatchTrial`) to the new standard, then runs the v2 logic. **One script handles both
  Bonsai versions** — this is the change you asked for.
- **`Behavior_ephys_preview`** → kept both: `Behavior_ephys_preview` (v2, with
  `sweep_type`) and `Behavior_ephys_preview_3panel` (the analysis-script version).
- **`make_windows_safe_path`, `camera_sort_priority`, `bandpass_filter_lfp`,
  spectral helpers, `wsdata_reader`, intrinsic analyzers** → were identical
  duplicates; collapsed to one copy each.

## Where to develop your ongoing analysis

Treat the package as your **stable library** and stop editing the five old scripts.

- **Day-to-day analysis** → write in `run_analysis.py` (or a notebook) that imports
  from `sippylab_analysis`. This is your working surface.
- **Data ingestion** → `run_intermediate_structure.py`. Paste your ingestion loop
  there; it now handles both Bonsai formats automatically.
- **The unfinished multi-sweep averaging** (your `sweep_analysis = False` that breaks
  after the first sweep) → implement in `run_analysis.py`.
- **New statistics** (permutation / cluster-based time-series tests) → add as
  functions in `plotting.py`, call them from `run_analysis.py`.
- **New behaviors / epoch types** → add to `behavior_alignment.py`.
- **New movement metrics** → `dlc_kinematics.py`.

Rule of thumb: reusable function → put it in the matching module; a specific
analysis or figure for a paper → keep it in `run_analysis.py`.

## WaveSurfer reading

`pywavesurfer` is vendored inside the package (BSD-3-Clause). Load `.h5`
acquisition files with:

```python
from sippylab_analysis import loadDataFile
file = loadDataFile(path, format_string='double')   # sweeps -> file['sweep_0001']['analogScans'], ...
```
Anywhere your old code did `from pywavesurfer import ws` / `ws.loadDataFile(...)`,
switch to the line above (or `from sippylab_analysis.pywavesurfer import ws`).
If you'd rather use the upstream package, `pip install pywavesurfer` instead.

## Verify once before trusting it

1. `pip install -e .`
2. In `run_analysis.py`, paste your analysis loop (after the function defs) and
   delete the duplicate `def`s you copied — they're imported now.
3. Run it on one cell you've analyzed before and confirm the intrinsic values,
   trial-aligned Vm, and LFP band power match your previous output.
4. Pay special attention to the `dlc_kinematics.py` functions (lifted from inline
   code) and `align_gostate_behavior` on an OLD-format Bonsai file.

## Vendored Dependencies

This project includes a vendored copy of `pywavesurfer` (BSD-3-Clause license)
in `pywavesurfer/`, used to load WaveSurfer .h5 files. The pip-distributed
version (as of mid-2026) has a version-parsing bug when reading WaveSurfer
1.0.2 files; the local copy works around it. See `pywavesurfer/ws.py` line ~46

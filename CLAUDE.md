# CLAUDE.md — sippylab_analysis

Context and hard-won lessons for working on this package. Read this before
touching the ingestion / behavior-alignment / DLC kinematics flow.

## What this is
A deduplicated Python package assembled from Mao-Ting's five original scripts
(`Individual_analysis_v2`, `Intermediate_structure`, `Intermediate_structure_v2`,
and two others). Function bodies were lifted **verbatim** — the logic is
unchanged from those validated sources. Only imports, module placement, and the
conflict patches in `README.md` were edited. **It imports cleanly and compiles.**

Used for in-vivo Go/NoGo electrophysiology + behavior + tracking analysis
(WaveSurfer ephys + Bonsai behavior states + DLC tracking of cam0 video).

## Environment
- Conda env **`ephys_behavior_analysis`** (NOT `DEEPLABCUT` — that's the
  whisker_dlc env). Some submodules (`bonsai_convert.py`, `interactive_preview.py`)
  pull in PyQt5/pyqtgraph at import; missing them breaks `import sippylab_analysis`.
- Windows; Python 3.x; key deps: `pandas`, `numpy`, `scipy`, `h5py`,
  `matplotlib`, `PyQt5`, `pyqtgraph`. Optional: vendored `pywavesurfer`.
- Repo root: `C:\CodexWorkspace\sippylab_pkg`
  (contains `setup.py`, `run_analysis.py`, the package, and `run_intermediate_structure.py`).

## Install (editable)
```bash
conda activate ephys_behavior_analysis
cd "C:\CodexWorkspace\sippylab_pkg"
pip install -e .
```
Then `import sippylab_analysis as sla` from anywhere.

## Module map
- `config.py` — sampling rates (`WS_FS=20000`, `CAM0_FS=200`, `CAM1_FS=60`),
  amplifier gains, sound-index maps, movement-detection thresholds, tone-exclusion
  window. Single source of truth.
- `io_utils.py` — `decode_data`, `normalize_bonsai_dataframe`, `load_h5_to_dict`,
  `h5_dict_pd`, `merge_h5_files`, dialog/path helpers.
- `ephys_processing.py` — AP removal (two variants), AP analyzers, WaveSurfer
  sweep handling, `datasortedbytime` (both flat and v2 signatures).
- `behavior_alignment.py` — `align_gostate_behavior` (handles BOTH old and new
  Bonsai formats), trial/whitenoise epochs, lick alignment, `normalize_epoch_data`.
- `dlc_kinematics.py` — bodypart kinematics, pupil-diameter + eye-closed
  detection, z-score movement onsets, tone-exclusion filter. See below.
- `pupil_face_analysis.py` — higher-level: per-sweep pupil/face/whisker analyzer
  that wires the DLC kinematics + tone events into events + tone-aligned epochs.
- `pupil_face_qc.py` — PyQt 3-panel QC preview (pupil-Z, face_2-Z, Whisker_1-Z
  with behavior-event overlays) and the `DLCQCRunner` ask-once gate around
  `analyze_dlc_sweep`.
- `lfp_spectral.py` — bandpass, Welch PSD, FFT, band power.
- `plotting.py` — `classify_expertise`, `get_mean_sem_n`, `safe_sem`, `dataplotting`.
- `interactive_preview.py` — PyQtGraph QC viewers (optional GUI).
- `bonsai_convert.py`, `bonsai_compat.py` — old/new Bonsai format bridge.
- `pywavesurfer/` — vendored WaveSurfer `.h5` reader (BSD-3, Janelia).
- `analysis_helpers.py`, `analysis_plotting.py` — domain-specific helpers used
  by `run_analysis.py`.

## DLC tracking layout (matches the whisker_dlc project)
Bodyparts in the DLC project (8): `Pupil_up`, `Pupil_down`, `Pupil_left`,
`Pupil_right`, `face_1`, `face_2`, `face_3`, `Whisker_1`.

The tracking `.h5` files this package consumes are produced by the
**whisker_dlc** pipeline (the trained model + good-tracking save). Column layout
is the standard DLC MultiIndex `(scorer, bodypart, coord∈{x,y,likelihood})`,
which all helpers below expect via `df_dlc.columns[0][0]` for the scorer.

## Pupil + face + whisker analysis (`pupil_face_analysis.py`)
For each cam0 sweep with a tone-event list (`sound_ws_indices`, in WaveSurfer
samples — exactly what `run_analysis.py` already builds from the Bonsai decode),
compute:

- **Pupil diameter** (open-eye only). Closed-eye frames are detected by
  pupil-point likelihood consensus (configurable; defaults match
  whisker_dlc/blinkcheck: `p_thresh=0.25`, `min_open=3`, `min_close_frames=2`)
  and **set to NaN in the diameter column**. Two event sets:
  - **Tone-aligned epochs** — slice diameter around each tone event
    (`±baseline/record`); closed frames inside an epoch are NaN so they don't
    contaminate averages.
  - **Spontaneous change events** — z-score crossings on `|Δdiameter|`
    (computed only over open-eye frames), then run the same tone-window
    exclusion as the existing movement detector.
- **face_2 movement** — z-score-of-distance threshold crossings (same pipeline
  as the existing Whisker_1 code, just bodypart='face_2'), excluding tone.
- **Whisker_1 movement** — unchanged pipeline; uses the same generic
  `compute_bodypart_kinematics` + `detect_movement_onsets` +
  `filter_spontaneous_movements`.

### Usage
```python
import pandas as pd
from sippylab_analysis import analyze_dlc_sweep, DLCQCRunner

df_dlc = pd.read_hdf(r"<...>_GoodTracking\<stem>.h5")
# `sound_ws_indices` is the Bonsai-derived tone-event list already built by
# run_analysis.py (Wavesurfer samples). `behavior_df` is the per-sweep state-
# transitions DataFrame (has columns 'Wavesurfer' + 'state_id'), used by the
# QC preview to overlay Go/NoGo/CatchGo/Hit/FalseAlarm onto the plots.

# --- Option A: one shot, no preview -----------------------------
res = analyze_dlc_sweep(df_dlc, sound_ws_indices)

# --- Option B: preview-gated loop (recommended for a real session)
runner = DLCQCRunner()                # asks once per cell until you say NO
for cell_id, df_dlc, sound_ws, beh in cells:
    res = runner.analyze(df_dlc, sound_ws,
                         behavior_df=beh, cell_id=cell_id)
    # ...use res as below
# DLCQCRunner asks "Preview cell N?" on each call. Saying NO at any point
# silences future asks for the rest of the session (call runner.reset() to
# re-enable). Analysis runs on every call regardless.

# Pupil
res['pupil_df']                  # per-frame diameter, eye_closed, Z-score_DiameterChange
res['tone_aligned_pupil']        # trials x frame_offsets (NaN where closed)
res['pupil_spont_ws_indices']    # spontaneous open-eye dilations/constrictions (ws-idx)

# Face_2 / Whisker_1 movement (already tone-excluded)
res['face_spont_ws_indices']
res['whisker_spont_ws_indices']
```

Or call the building blocks directly:
- `compute_pupil_diameter(df_dlc, ...)` — diameter + eye_closed mask.
- `compute_bodypart_kinematics(df_dlc, bodypart, ...)` — generic distance + Z-score.
- `pupil_tone_aligned_epochs(pupil_df, sound_ws_indices, ...)`.
- `spontaneous_pupil_events(pupil_df, sound_ws_indices, ...)`.
- `spontaneous_movement_events(df_dlc, bodypart, sound_ws_indices, ...)`.
- `qc_preview_dlc_sweep(df_dlc, behavior_df=..., ...)` — the PyQt preview
  alone (no question, no analyze). Useful for ad-hoc inspection.

### QC preview panels + overlays
`qc_preview_dlc_sweep` opens a 3-panel pyqtgraph window (linked x-axis, time in
seconds), all signals in z-score:
1. **Pupil |ΔDiameter|** — open-eye change-Z (closed-eye spans shaded grey).
2. **face_2 distance** — Z-score of frame-to-frame distance.
3. **Whisker_1 distance** — Z-score of frame-to-frame distance.

A horizontal dashed line marks `MOVEMENT_THRESHOLD_Z` (the detector threshold).
`face_2` is green and `Whisker_1` is blue everywhere in DLC QC: movement
traces, accepted/rejected onset markers, video tracking dots, and legends share
one color mapping. Accepted events remain filled and tone-excluded events remain
hollow/dim in the same body-part color.
Behavior events from `behavior_df` are drawn on every panel:
- Go (red) / NoGo (green) / CatchGo (purple) / Tone (grey) → filled vertical bars
- Hit (gold) / FalseAlarm (magenta dashed) → vertical infinite lines

`behavior_df` must have columns `Wavesurfer` (sample index) and `state_id`
(string outcome / state) — the same DataFrame format the existing
`Behavior_ephys_preview` already uses.

## Lessons learned (do not relearn these the hard way)

### GUI plotting uses Agg plus embedded Qt previews
`run_gui.py` intentionally forces Matplotlib's non-interactive `Agg` backend so
figures are not duplicated in native Matplotlib windows. During each cell run,
`MatplotlibPreviewPatch` intercepts analysis-level `plt.show(...)` calls and
renders requested previews inside interactive `QtFigureDialog` windows; normal
SVG/PNG saving still runs through `save_figure_multi(...)` before the preview.
Preview dialogs must be parented to the active GUI window and explicitly
raised/activated on Windows. They are persistent **non-modal** windows: never
call `QDialog.exec_()` for analysis previews, because it was observed to return
`result=1` immediately without displaying. Instead show one non-modal dialog and
wait in a dedicated `QEventLoop`; closing it or clicking Next quits the loop, so
the next figure appears sequentially. Retain the active dialog in
`_QT_FIGURE_WINDOWS`. Its action buttons must not be Qt defaults.
Do not call `plt.show()` after `run_cell()` returns: the preview patch is no
longer active at that point, so `Agg` can only issue a non-interactive-canvas
warning. Every new analysis must be runnable from the GUI, honor its Save and
Preview settings, and run/report its associated statistics from the GUI step.

Every analysis figure must save through `save_figure_multi(...)`. The saver
wraps axes titles/suptitles to the available panel width and exports both SVG and
PNG with `bbox_inches='tight'` plus padding, preventing long titles or other
outside-axis artists from being clipped. Any unavoidable legacy direct save must
use the same tight bounding-box and padding convention.

### Movement-onset QC: pass CAMERA FRAMES, never WaveSurfer samples (2026-07-09)
`qc_preview_dlc_sweep(..., onset_frames=...)` marks the detected movement onsets on
the pupil/face/whisker panels so you can check they are labeled correctly (Step 8 =
Section 3.1, Steps 15/16 = passive movement). Same 2×2 layout: panels + video with
DLC tracking overlay.

- The movement panels are **camera-native**. `onset_frames` values must be camera
  frames. Onset detectors return `*_onset_frames` (camera, pre-exclusion) **and**
  `*_spont_ws_indices` (WaveSurfer, post-exclusion) — mixing them silently shifts
  every marker by the per-sweep clock offset (seconds).
- Use `ws_indices_to_cam_frames(ws, offset=...)` to map the KEPT onsets back, with
  the **same `offset`** the analysis used (`DLCQCRunner.analyze(..., offset=)`).
  Both Section 3.1 and the passive helper estimate their sweep's offset from
  paired `Wavesurfer`/`cam0_index` metadata and pass it through every stage.
- `onset_frames_from_result(res, offset=…)` builds the dict; pupil is split into
  Dilation/Constriction via `directional_pupil_onsets` (the magnitude detector in
  `analyze_dlc_sweep` does not preserve direction).
- **`DLCQCRunner.analyze` runs the analysis BEFORE the preview** — previewing first
  would have no onsets to mark. Don't "restore" the old order.
- Pass the per-sweep offset as `offset=` to `DLCQCRunner.analyze`; the runner
  threads that one value through tone exclusion, returned WaveSurfer indices,
  and QC marker mapping. Before the 2026-07-10 fix, `onset_offset=` affected only
  the marker mapping while `analyze_dlc_sweep` silently excluded with offset 0.
- Passive Whitenoise/Chords movement uses the same rule as GoNoGo: estimate the
  offset from that sweep's paired `Wavesurfer`/`cam0_index` metadata and thread it
  through analysis, QC, tone exclusion, returned WS indices, and Vm slicing.
  Missing paired alignment is a skip/error condition, never an `offset=0` fallback.
- Kept onsets render filled; rejected ones hollow (they sit inside a shaded window).

### Representative figures: raw trials + mean, NO SEM band (2026-07-09)
`plot_passive_level_panels` branches on `unit`:
- `unit='cell'` (GROUP)  → mean + across-cell SEM band; per-cell traces NOT drawn.
- `unit='animal'` (LFP GROUP) → mean + across-animal SEM band; each input trace
  is already the animal mean after pooling all eligible recordings/trials.
- `unit='mouse'` (MOVEMENT GROUP) → mean + across-mouse SEM band; each input
  trace is the mouse mean after pooling tone-aligned trials from its cells.
- `unit='trial'` (REPRESENTATIVE) → that cell's raw trials + their mean, **no SEM**.
  One cell's trial-to-trial spread is not a population estimate, so a SEM band there
  is misleading.

For any group unit, N=1 draws the mean only: no individual-sample overlay and no
artificial SEM band, because SEM is undefined for one sample.

The representative **intrinsic current-step** figure follows a different raw
acquisition convention: concatenate characterization records in acquisition
order and plot one continuous black Vm line with the matching continuous current
injection beneath it. Do not overlay/reset individual 2 s sweeps to time zero.
Section 4.5 prompts for a current range (`MIN:MAX`, one exact value, or `ALL`)
and concatenates only qualifying sweeps. GUI Step 13 / Section 4.6 concatenates
all Optopatch records in acquisition order, reports the available continuous
duration, and prompts for a time range in seconds (`START:END` or `ALL`). The
cropped Vm/light plot keeps the requested absolute time on its x-axis. These
must remain literal `input()` prompts so terminal runs ask interactively and
`run_gui.py` can expose the same values through `_INPUT_FORMS`.

### Randomized QC preview sampling (2026-07-13)
GoNoGo Step 6 spontaneous-lick QC, GoNoGo Section 3.1 DLC QC, and the passive
Whitenoise/Chords movement steps prompt for how many QC samples to preview. A
blank answer defaults to **5**; a nonnegative integer requests that many; `ALL`
previews every eligible cell. Build candidates from unique cells with the data
needed by that QC (Vm + lick traces for Step 6; matching DLC tracking for
movement), shuffle the complete candidate list, and preview only the selected
subset. The scientific analysis must still run for every eligible cell. Keep a
literal `input()` in each QC cell for script mode and the shared
`"qc samples to preview"` entry in GUI `_INPUT_FORMS`, so GUI users can type the
same value. Print the randomized selection to the terminal/log for auditable QC
bookkeeping within that run.

### Go/No-Go selected comparisons and standalone steps (2026-07-17)
The Go/No-Go representative-outcomes cell is displayed immediately after the
manual comparison as Step 5. The former Steps 5-8 are displayed as Steps 6-9:
first lick, spontaneous lick + QC, movement QC/dataset construction, and
movement visualization/statistics.

After the shared Steps 1-3 have built the pooled datasets, every later Go/No-Go
cell must be runnable without executing the manual-comparison Step 4. Shared
whitelists/context therefore belong to Step 3, not to a Step 4 side effect.
Movement visualization is the only analysis that needs derived DLC datasets;
the GUI automatically runs the same movement QC/builder when those datasets are
missing or its visible QC/parameter/exclusion configuration changed.

First-lick, spontaneous-lick, and movement visualization now produce exactly
one form-selected Group A/Group B comparison. They preserve their established
trace/histogram layouts and add two-panel cell/mouse heatmaps. Mann-Whitney uses
independent eligible units; Wilcoxon retains exact shared identities
(`Mouse_ID:Cell_counter` for Whole-cell, `Mouse_ID` for LFP/mouse-level
movement) and keeps paired heatmap rows aligned. Ordered row mappings, heatmap
values, and per-bin p-values are saved beside the figures. These steps do not
emit the manual comparison's scalar ΔVm/slope/AUC figures.

Spontaneous-lick QC and movement QC retain the literal `0`/number/`ALL` prompt,
randomized preview subset, and all-eligible-data analysis rule. A direct
movement-visualization run invokes that same QC implementation rather than a
second silent builder.

### Catch trials NEVER anchor a tone-exclusion window (2026-07-09)
On a catch trial **no sound is played**. So a lick or movement occurring near a
catch trial is *spontaneous* — there is nothing for it to have been evoked by.
Including catch rows in the tone list silently deleted good spontaneous data.

- Build every tone-exclusion list from **`config.SOUND_PLAYED_STATES`**
  (`'Go', 'NoGo', 'Tone'`). Never hand-write `isin(['Go','NoGo','CatchGo',...])`.
- This feeds `spontaneous_lick_onsets(..., sound_ws_indices)` (Section 2.2) and,
  via `analyze_dlc_sweep`, `spontaneous_movement_events` /
  `directional_pupil_onsets` / `filter_spontaneous_movements` (Section 3.1).
- Catch trials are still **trials**: they remain in trial grouping/boundaries
  (`behavior_alignment.py` `gonogo_df`, `STIMULUS_STATES`) and in the QC overlays
  (which read `behavior_df`/`state_id`, not the tone list — catch bars still show).
  Only the *exclusion anchor* drops them.
- Passive (Whitenoise/Chords) sweeps have no catch trials, so they are unaffected.

### Group figures split by CELL TYPE × BEHAVIOR GROUP (2026-07-09)
Every group-level figure — GoNoGo **and** passive (Whitenoise / Chords) — is
separated two ways: by `Cell_type` (D1 / D2 / CIN) **and** by behavior group
(**Naive** / **Expert**). Never plot one without the other.

The metadata-selected **LFP** path is the explicit exception: LFP has no neuronal
cell type, so figures split by behavior group only and use one animal as the
statistical unit. Do not label an LFP row D1/D2/CIN or report recording/trial N as
animal N.

- The behavior group comes from the per-cell `Group` metadata column via
  `classify_expertise(Group)` (`sippylab_analysis/plotting.py`) — a substring
  match on "expert" / "naive", else `'Other'`.
- `Group` is stamped on **every** sweep row by `run_intermediate_structure.py`
  regardless of `Sweep_type`, so it is available on passive sweeps even though
  `dataset_cells` / `Behavior_Category` (built in Section 1) are empty in passive
  mode — that branch skips the GoNoGo pooling loop entirely.
- Cells classifying as `'Other'` are **dropped**, not lumped into a third bucket.
  This matches GoNoGo Section 2, which only ever loops `['Naive', 'Expert']`.
- Passive helpers take a `behavior_group=` kwarg beside `cell_type=`:
  `_build_passive_dataset(...)` filters rows. Passive movement Family A pools
  tone-aligned DLC trials across every cell of a mouse, applies eligibility after
  pooling, and plots one mean per mouse by behavioral subgroup (Chords retains
  its Expert Go-tone split). Family B remains cell type × plain Naive/Expert;
  it never uses the Go-tone split, so missing tone assignment cannot remove a
  cell from spontaneous-movement Vm/LFP.
- Only make the output directory **after** the `n_cells == 0` guard — with the
  split there are 2× the combinations and most are empty for any given dataset.

**Chords only:** the Expert group is additionally sub-split by the mouse's **Go
tone** (5.6 kHz vs 11 kHz) → subgroups `Naive`, `Expert_5p6kHz`, `Expert_11kHz`.
Naive stays whole (the Go tone only carries meaning once the mouse has learned it).
Whitenoise and GoNoGo keep the plain Naive/Expert split.

- Go/NoGo tone assignment is **counterbalanced per mouse**, so the tone is a
  property of the MOUSE, not of a sweep — and there is **no metafile column** for
  it. `_mouse_go_tone(mouse)` recovers it from the Bonsai `'Go'` state row of that
  mouse's **GoNoGo** sweeps (Sound ID 29/30 → `config.TONE_MAP`), which are present
  in `final_master_dataset` even when `ANALYSIS_TYPE == 'chords'`. Passive sweeps
  carry chord/noise Sound IDs, so the tone can never be read from them. Cached per
  mouse (`_GO_TONE_CACHE`), including the `None` result.
- A mouse with Chords sweeps but **no usable GoNoGo sweep** has no derivable Go
  tone; those cells are **skipped and named in the log**, never silently pooled.
- `_tone_tag('5.6 kHz') -> '5p6kHz'` for paths/filenames (no spaces or dots);
  `_group_display('Expert_5p6kHz') -> 'Expert, 5.6 kHz Go tone'` for figure titles.
  Never put the raw label in a path.

### Per-cell brain-region storage + selected Whole cell/LFP routing (2026-07-14)
`run_intermediate_structure.py` now records the region for each accepted cell,
instead of treating the Excel `Brain Region` column as one global recording map:

- During the intrinsic pre-check, GUI and script mode require a **Whole-cell
  brain region for every accepted cell**. The first nonblank Excel region is only
  a default. Rejected cells receive no stored ID or region.
- Characterization and Optopatch rows store `[whole_region, null]`; Optopatch
  copies the accepted Characterization cell's region and hard-fails if its raw
  filename cell ID has no accepted mapping.
- For GoNoGo, Whitenoise, and Chords, the first accepted sweep that keeps LFP
  requires an LFP region. It is cached per cell and reused across behavior sweep
  types. A kept-LFP row stores `[whole_region, lfp_region]`; an excluded-LFP row
  stores `[whole_region, null]`.
- In the intermediate GUI that cached LFP region remains editable on every
  behavior sweep. Correcting it updates the per-cell cache, all previously
  retained LFP rows for that cell, and subsequent retained rows, preventing one
  cell from acquiring conflicting LFP-region metadata mid-session.
- Every new row carries `Brain_Region_Schema = "whole_lfp_pair_v2"`. The two
  positions are fixed and never inferred from list length. `RSP` and `RSC`
  canonicalize to `RSC` before storage, prompting, filtering, grouping, paths,
  and reports.
- New ingestion does **not** write `Recording_Info_JSON`. Analysis compatibility
  precedence is: versioned fixed pair, then old `Recording_Info_JSON`, then the
  original legacy `Brain_Region` convention. Any nonblank disagreement between
  sources raises a descriptive error instead of silently choosing a region.

Step 3 asks for one **Whole-cell brain region** and then one **LFP brain region**
available within those selected Whole-cell cells (`NONE` skips LFP). The GUI uses
dependent dropdowns: changing the Whole-cell region refreshes the valid LFP
choices. The Whole-cell/Vm pipeline uses every selected Whole-cell-region cell,
while every later LFP loop is restricted to the one selected LFP region. Outputs
are isolated as:

- `<mode>/<whole-region>/Whole_cell/...`
- `<mode>/<whole-region>/LFP/<lfp-region>/...`

`recording_selection.csv` records mouse, stored cell ID, Whole-cell region, LFP
region, metadata source, and selected-row count. GUI and script execution use the
same resolver and output structure.

Whole-cell and LFP exclusions are independent. `EXCLUDE_MICE` and
`EXCLUDE_CELLS` affect Whole-cell results; `LFP_EXCLUDE_MICE` affects only LFP
animal-level results, including Section 3 movement processing. The GUI exposes
both lists in separate fields. LFP plot limits are also independent and GUI
editable: `lfp_ylim` / `lfp_heatmap_vlim` for GoNoGo group plots,
`lfp_onset_ylim` / `lfp_onset_heatmap_vlim` for lick/movement-onset plots, the
per-step `wn_group_lfp_ylim` / `ch_group_lfp_ylim` and representative LFP
limits, per-step Whole-cell/LFP passive heatmap limits, and the passive movement
LFP onset limits for Whitenoise/Chords. `None` or `AUTO` retains automatic
scaling.

GoNoGo LFP trial eligibility is independently editable through
`gonogo_lfp_min_trials`. Each passive Whitenoise/Chords group and movement step
owns its own Whole-cell/LFP threshold pair (`*_vm_min_trials` and
`*_lfp_min_trials`), so those four steps remain independently configurable and
runnable. Passive group steps also own independent x-limits, separate
Whole-cell/LFP trace y-limits, and separate Whole-cell/LFP heatmap color ranges.
A wider passive x-limit expands the extracted epoch automatically; the
scientific baseline subtraction remains `-0.2..0 s`. Representative figures
show every available trial and deliberately ignore population minimum-trial
thresholds.

Whole cell preserves the established per-cell pipeline. LFP uses
`Sweep_ws_LFP` in physical µV, with raw baseline subtraction only—no AP removal,
spike detection, bandpass, or spectral transform in this path. Pool trials from
all eligible recordings/cells belonging to an animal first, then emit exactly one
animal mean for GoNoGo, Whitenoise, Chords, first/spontaneous lick, and movement-
aligned analyses. QC remains randomized and recording-level; statistics and SEM
are animal-level. LFP scalar outputs are signed early mean (20–50 ms), early
slope, signed mid/late means, and mid/late AUC; firing/AP and intrinsic/F-I/
rheobase/Optopatch cell analyses are skipped. Chords retains the Expert Go-tone
split. Passive representative LFP figures pool all selected-animal recordings
and remain saveable/previewable through the same GUI figure path.

Whenever a representative, group, movement, or statistics figure is added or
changed, verify all three GUI guarantees before handoff: it can be previewed one
figure at a time, it honors the save controls, and its statistical unit/output
location is documented in this file. Terminal mode must retain literal prompts
for inputs that the GUI exposes.

`analysis_parameters.txt` remains the reproducibility record. The runner does
not render a separate `analysis_pipeline` figure; parameter snapshots are text
only.

### Event ↔ WaveSurfer alignment — THE canonical rule (read this before touching any slicing)
There are **two clocks** in every sweep and they are **offset by seconds** (not
a rate/drift difference — the slope is exactly `WS_FS/CAM0_FS`; only the origin
differs, because WaveSurfer arms before the camera starts):

- **WaveSurfer clock** (`WS_FS = 20000`): Vm, LFP, the lick analog trace
  (`Sweep_ws_Vm` / `Sweep_ws_LFP` / `Sweep_ws_licks`), and the tone
  **`Wavesurfer`** column in `Bonsai_StateTransitions`.
- **Camera clock** (`CAM0_FS = 200`): all DLC / movement signals (pupil, whisker,
  face — one sample per video frame). The video-aligned camera frame of each
  Bonsai row is the **`cam0_index`** column (built by `align_gostate_behavior`
  from `Camera_timestamp` / `Camera_harp_timestamp`).

**Rule: slice/place each event on the clock its TRACE lives on. NEVER mix.**

- Slicing a **camera-native** signal (movement, pupil) at a tone? Use the tone's
  **`cam0_index`** directly (`t = cam0_index / CAM0_FS`). Do **not** use
  `Wavesurfer / ratio` — that is off by the per-sweep offset (~2–9 s on real
  data; e.g. MTH084 cell1 ≈ 4.51 s ≈ 903 frames). `signal_epochs_by_outcome`
  and `pupil_tone_aligned_epochs(..., tone_cam_frames=...)` already do this;
  the naive `_ws_to_cam` is a **fallback only** for old data with no `cam0_index`.
- Detecting a movement onset in **camera frames** and then slicing **Vm**
  (WaveSurfer-native) around it? Map the frame to a WaveSurfer sample with the
  **per-sweep offset**: `ws = (WS_FS/CAM0_FS) * cam_frame + offset`, where
  `offset = median(tone_Wavesurfer − ratio * tone_cam0_index)` over that sweep's
  tone rows. This is the `offset=` argument of
  `filter_spontaneous_movements` (threaded through `spontaneous_pupil_events`,
  `directional_pupil_onsets`, `spontaneous_movement_events`); `run_analysis.py`
  Section 3.1 computes `_cam_ws_offset` per sweep and prints an `[align]` line.
- Purely **WaveSurfer-native** work (spontaneous-lick onsets → Vm slicing in
  Section 2.2; tone-exclusion of lick bouts) needs **no conversion** — lick
  trace and Vm and `Wavesurfer` are all the same clock. Compare directly.
- **QC overlays** (`_add_event_overlays`) take an explicit `clock=` argument:
  `'cam'` for the DLC movement panels + video (camera-native trace), `'ws'` for
  the lick/Vm panels (WaveSurfer-native trace). Auto-detecting `cam0_index` is
  the wrong default for a WS-native panel — pass `clock='ws'` there (this was the
  Section 2.2 lick-QC misalignment bug).

Tone-event source (unchanged): for GoNoGo/Chords sweeps, Bonsai state
transitions filtered to `state_id ∈ {Go, NoGo, CatchTrial, Tone}`; for
Whitenoise, the `Sound` column filtered to `{15,16,17,18}` (dB indices).

### WaveSurfer channel UNITS changed between recording generations (2026-07-09)
`loadDataFile(..., 'double')` returns each channel in its **native unit**
(`header['AIChannelUnits']`), because the reader divides the ADC volts by
`header['AIChannelScales']` (documented as **"V per native unit"**). That native
unit is a WaveSurfer *setting* and Mao-Ting changed it:

| | Vm (AI0) | LFP (ch1, behavior file) |
|---|---|---|
| OLD (MTH084/097/**098**) | `V`, scale **1.0** | `V`, scale **1.0** |
| NEW (MTH103+) | `mV`, scale **0.01** | `mV`, scale **0.1** |

When `scale == 1` the file holds plain ADC volts and the **amplifier gain is NOT
applied** → divide by the gain. When `scale != 1` the gain is **already folded
into the scale** (`0.01 V/mV` = 10 V/V = the x10 headstage), so the native value
IS the physical one. Hence:

- Vm→mV: old `x1000/VM_GAIN` (= **x100**); new **x1**.
- LFP→µV: old `x1e6/LFP_GAIN` (= **x10000**); new **x1000**.

Hardcoding `analogScans[0]*100` (as the original code did) gives **-7487 mV** on
MTH103. Use **`ephys_processing.ws_channel_factors(file)`** → `{'vm_to_mV',
'lfp_to_uV'}`, and read it **BEFORE** `del file['header']` (every call site in
`run_intermediate_structure.py` does this now, passing `vm_to_mV=` into
`wsdata_reader` / `process_and_append_sweeps`). Both helpers default to the
historical x100 when the header is absent, so old behavior is bit-identical.
Verified on real data: MTH098 → -92.8 mV, MTH103 → -72.1 mV (both physiological).
The `lfp_gain = 10` local in `run_intermediate_structure.py` is a legacy name —
the real gain is `config.LFP_GAIN = 100` (`V*100000/10` == `V*1e6/100`).

### Movement onset detector quirk
- `detect_movement_onsets` has a subtle issue carried over from the original
  inline code: the baseline-quiescence window **includes the onset frame
  itself** (`iloc[i-1-baseline*fs : i]`). For real signals (z≈4–8) this is
  fine, the spike averages out across ~40 baseline frames. But for synthetic
  *step* changes (z≈30) the onset frame alone shifts the baseline mean above
  `base_thres` and the onset gets rejected. So synthetic tests need gradual
  ramps; real recordings work as documented.

### Eye-closed / pupil pipeline
- This package consumes good-tracking files produced by the **whisker_dlc**
  pipeline (now pupil-aware: pupil points are masked but NOT interpolated, and
  likelihood is preserved). The eye-closed detector here re-derives `eye_closed`
  from likelihood inside this package, so it's robust even if a caller passes
  a file from a different cleaning pipeline.
- For tone/stimulus-aligned epochs in **GoNoGo, Whitenoise, and Chords**, we
  leave `eye_closed` frames as NaN inside the epoch — better than dropping the
  whole trial. `np.nanmean`/`nanstd` across trials ignore blinks naturally. If
  the complete pre-stimulus baseline is closed/NaN, that epoch is dropped
  because it cannot be baseline-corrected. Apply this rule before passive
  per-level trial/cell averaging as well as in GoNoGo outcome slicing.

### Bonsai compatibility
- `align_gostate_behavior` handles **both** old (`Id/ElapsedTime/Trial`, `CatchTrial`)
  and new Bonsai formats by calling `normalize_bonsai_dataframe` first. Don't
  branch on Bonsai format in caller code; let this function handle it.

### State filtering — `Lick` rows (new acquisition)
- The newer **Python** acquisition (`maotinghsu/gonogo_task`, the port of the
  `2p_GoTone_modifiedLickTask` Bonsai workflow) writes an explicit **`Lick`**
  state row to `GoTone_StateTransitions.csv` at *every* detected lick (from the
  ITI loop, the Go response window, and the NoGo response window). These are
  sensor events, NOT trial outcomes — they MUST be filtered out before trial
  grouping / alignment or they corrupt iloc-based stimulus/outcome indexing.
- Filtered in three places (all updated 2026-06-23): `config.UNWANTED_STATES`,
  the two local drop-lists in `behavior_alignment.py`
  (`align_gostate_behavior` line ~115 and `process_behavior_and_ephys` line
  ~466), and the SECTION 2.5 QC-overlay drop-list in `run_analysis.py`.
- That same acquisition **no longer emits `ITIProlonged`** (the lick that caused
  prolongation is captured by a `Lick` row); `ITIProlonged` is kept in the
  filters anyway for backward-compat with older Bonsai data — harmless no-op on
  new data. There is **no `Blink` state** in `gonogo_task` — don't filter it.
- Canonical state_id set (from gonogo_task): `ITI, Lick, Go, NoGo, CatchGo,
  CatchNoGo, Hit, Miss, CorrectRejection, FalseAlarm, CatchHit, CatchMiss,
  Penalty, ManualReward, PostSessionCapture`. New `state_id` values are safe
  (consumers use whitelists / `.get(...,grey)`), but new NON-trial sensor rows
  like `Lick` need adding to the drop-lists above.

### Misc
- The `dlc_kinematics.py` originals (per `README.md`) were lifted from inline
  procedural code, not clean function defs. The newly added pupil + generic-
  bodypart helpers reuse the same z-score-of-distance recipe, so any future
  fix to that recipe should be applied to all of them.
- `WaveSurfer` files are read by the **vendored** `pywavesurfer` (workaround
  for a version-parsing bug in the pip-distributed copy when reading
  WaveSurfer 1.0.2 files). Use `from sippylab_analysis import loadDataFile`.

## Diagnostic workflow (debugging "why didn't event X fire?")
1. Inspect kinematics: `kin['Z-score_Distance']` (or `Z-score_DiameterChange`
   for pupil). Look at the max and where it lands relative to the expected
   event time.
2. Compare against thresholds in `config.py`: `MOVEMENT_THRESHOLD_Z` (default
   3.0), `MOVEMENT_BASELINE_THRESHOLD` (0.2), `MOVEMENT_MIN_ITI_SEC` (1.0).
3. If detections fire but get filtered: print the raw onset list before
   `filter_spontaneous_movements` and the `sound_ws_indices` list. Tone window
   is `±0.3 s / +1.0 s` around each sound (configurable via the env constants).
4. For pupil specifically: check `pupil_df['eye_closed'].sum()` and the
   distribution of likelihoods. The detector zeros out closed frames before
   z-scoring, so a closed-eye sweep will produce no onsets (correct).

## HPC notes
- Headless-friendly: kinematics, alignment, ephys, LFP, plotting (`Agg` backend).
- NOT headless: `interactive_preview.py` (PyQtGraph), any GUI file dialogs.

## Current status
- **2026-07-02 — clock-alignment overhaul (see "Event ↔ WaveSurfer alignment").**
  Fixed the systemic camera-vs-WaveSurfer clock mixing: tone-aligned movement and
  tone exclusion now use `cam0_index` / the per-sweep `offset` (previously off by
  ~2–9 s per sweep). `_add_event_overlays` got an explicit `clock=` arg — the
  Section 2.2 lick QC was drawing tone/outcome bars on the camera clock over a
  WaveSurfer-native lick trace; now `clock='ws'`. DLC QC uses `clock='cam'`.
  Section 3.1 Family B now also drops movement onsets within
  `FAMILYB_LICK_EXCL_SEC` (= 1.0 s) of a lick onset via the new
  `filter_events_near_licks` (WS-vs-WS, no conversion). NOTE: Section 3.1/3.2
  movement results changed vs. earlier runs because of the corrected alignment.
- Pupil/face/whisker analysis added 2026-06-21: `compute_pupil_diameter`,
  generalized `compute_bodypart_kinematics`, plus `pupil_face_analysis.py` with
  per-sweep `analyze_dlc_sweep` and tone-aligned epoch extraction.
- All existing whisker code (`compute_whisker_kinematics`, etc.) preserved as
  thin wrappers — existing `run_analysis.py` continues to work unchanged.
- Synthetic end-to-end test passes: eye_closed detection, NaN-blanking,
  tone-aligned epoch shape, z-score detection, tone-window exclusion.
- Not on GitHub (vs. whisker_dlc which is at `maotinghsu/Pupil_whisker_tracking`).

## Open items / roadmap
- Verify on one real sweep that pupil event counts match expectations from a
  fresh whisker_dlc good-tracking file.
- Extend tone-aligned analysis to face_2 / Whisker_1 if needed (the building
  blocks support it: pass any bodypart through `compute_bodypart_kinematics`
  and slice around tone events the same way as pupil).
- Consider adding a small `run_pupil_face_analysis.py` at the project root as
  a runnable example, parallel to `run_analysis.py`.

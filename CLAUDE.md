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
- Repo root: `C:\ClaudeWorkspace\Individual Folders\Mao-Ting\Code\sippylab_pkg`
  (contains `setup.py`, `run_analysis.py`, the package, and `run_intermediate_structure.py`).

## Install (editable)
```bash
conda activate ephys_behavior_analysis
cd "C:\ClaudeWorkspace\Individual Folders\Mao-Ting\Code\sippylab_pkg"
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
Behavior events from `behavior_df` are drawn on every panel:
- Go (red) / NoGo (green) / CatchGo (purple) / Tone (grey) → filled vertical bars
- Hit (gold) / FalseAlarm (magenta dashed) → vertical infinite lines

`behavior_df` must have columns `Wavesurfer` (sample index) and `state_id`
(string outcome / state) — the same DataFrame format the existing
`Behavior_ephys_preview` already uses.

## Lessons learned (do not relearn these the hard way)

### Tone alignment
- Tone events live in **WaveSurfer samples** (`WS_FS`), DLC data in **camera
  frames** (`CAM0_FS`). Convert with `ratio = WS_FS / CAM0_FS` (= 100).
- For GoNoGo/Chords sweeps the tone events come from Bonsai state transitions
  filtered to `Id ∈ {Go, NoGo, CatchTrial, Tone}`. For Whitenoise it's the
  `Sound` column filtered to `{15,16,17,18}` (the dB indices). Don't confuse
  the two — they use different Bonsai columns.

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
- For tone-aligned epochs we leave `eye_closed` frames as NaN inside the
  epoch — better than dropping the trial. `np.nanmean`/`nanstd` across trials
  ignore blinks naturally.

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

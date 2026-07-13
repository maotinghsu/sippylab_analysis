# AGENTS.md - sippylab_analysis

Instructions for coding agents working in this project. Read `CLAUDE.md` before
editing: it is the long-form record of domain decisions, validation history,
clock-alignment rules, and recent fixes. Some status text has drifted from the
executable code, so `config.py` and current call sites win when they disagree.
Keep both guides consistent when a change alters a domain rule.

## Project Scope

This package analyzes in-vivo Go/NoGo electrophysiology, behavior, and video
tracking data. It combines WaveSurfer recordings, Bonsai state transitions,
and cam0 DeepLabCut output. The package was deduplicated from validated lab
scripts, so preserve established behavior unless the requested change clearly
requires a correction.

Related projects are separate ownership boundaries:

- `Pupil_whisker_tracking` produces the cleaned DLC tracking files consumed
  here.
- `gonogo_task` and `aud_response_task` produce acquisition sessions consumed
  here.
- Do not edit or synchronize sibling projects unless the user asks.

## Environment

The existing workstation uses `ephys_behavior_analysis`; do not use the
DeepLabCut environment. A fresh `conda env create -f environment.yaml` instead
creates an environment named `sippylab_analysis`, so check which environment
exists rather than assuming the two names are interchangeable.

```powershell
conda activate ephys_behavior_analysis
cd "C:\CodexWorkspace\sippylab_pkg"
pip install -e .
```

Core dependencies include NumPy, pandas, SciPy, h5py, and Matplotlib. PyQt5 and
pyqtgraph are required even for the package-level import because GUI-backed
modules are imported by `sippylab_analysis.__init__`. Headless runs can cover
kinematics, alignment, ephys, LFP, and plotting, but not interactive previews
or file dialogs.

## Entry Points And Modules

- `run_intermediate_structure.py`: ingest raw session data and build the
  intermediate dataset.
- `run_analysis.py`: run the main behavior/ephys/DLC analysis sections.
- `run_gui.py`: configure and launch analysis interactively.
- `sippylab_analysis/config.py`: sampling rates, gains, state maps, thresholds,
  and exclusion windows. Treat it as the single source of truth.
- `behavior_alignment.py`: Bonsai compatibility and trial/epoch alignment.
- `ephys_processing.py`: WaveSurfer scaling, AP removal, and sweep processing.
- `dlc_kinematics.py`, `pupil_face_analysis.py`, `pupil_face_qc.py`: movement,
  pupil, onset, and QC workflows.
- `analysis_helpers.py`, `analysis_plotting.py`: analysis-specific metrics and
  figures used by `run_analysis.py`.

The runner scripts execute top-level work and open dialogs; do not import them
as library modules. `run_gui.py` parses their `#%%` cells and depends on cell
ordering, so preserve cell boundaries or update and test the GUI mappings in
the same change. Keep GUI-editable parameters as simple top-level assignments.
Treat `sippylab_analysis/pywavesurfer/` as vendored code and edit it only for a
reader-specific fix.

## Non-Negotiable Invariants

- WaveSurfer traces use `WS_FS = 20000`; cam0 tracking uses `CAM0_FS = 200`.
  Slice events on the clock native to the trace. For camera-to-WaveSurfer
  conversion, use the per-sweep offset documented in `CLAUDE.md`; do not merely
  divide or multiply by the sample-rate ratio.
- Thread that same offset through detection, tone exclusion, returned
  WaveSurfer indices, Vm slicing, and QC mapping. Audit the full call chain when
  touching `analyze_dlc_sweep`, `DLCQCRunner`, or passive movement analysis;
  passing an offset only to the preview does not correct the analysis.
- Camera QC onset markers are camera frames. Convert kept WaveSurfer indices
  with `ws_indices_to_cam_frames(..., offset=...)` when needed.
- Catch trials contain no played sound. Build tone-exclusion anchors from
  `config.SOUND_PLAYED_STATES`; retain catch trials for trial grouping and QC.
- New acquisition files contain `Lick` state rows. They are sensor events, not
  trial outcomes, and must be removed before trial grouping.
- Read WaveSurfer channel units/scales with `ws_channel_factors(file)` before
  deleting the header. Do not restore hard-coded Vm/LFP conversion factors.
- Lick detection uses a 100 ms (`0.1 s`) refractory by default to suppress
  piezo ring-down re-crossings.
- Group figures split by cell type and Naive/Expert behavior group. Chords
  further split Expert mice by their counterbalanced Go tone. Drop `Other`
  rather than pooling it silently.
- Representative (`unit='trial'`) panels show raw trials plus their mean and no
  SEM band. Group (`unit='cell'`) panels use across-cell SEM.
- Preserve the declared statistical unit. Do not present trial-level variation
  as an across-cell or across-mouse population estimate.
- Run package-level import checks in `ephys_behavior_analysis`; a bare system
  Python without PyQt5 is not a supported environment.

## Verification

There is no comprehensive committed unit-test suite. Scale verification to the
change and prefer small synthetic tests around the touched behavior.

```powershell
python -m compileall -q sippylab_analysis run_analysis.py run_intermediate_structure.py run_gui.py
python -c "import sippylab_analysis; print('import ok')"
```

For GUI/QC changes, use an offscreen smoke test where possible, then state what
still requires interactive or real-data validation. Do not run the full
analysis pipeline against lab data, overwrite outputs, sync mirrors, or push
changes unless the user explicitly requests it.
